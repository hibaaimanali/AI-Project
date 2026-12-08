"""Screen fingerprint losses, continue the winner, and verify with MS-GPT."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mist.metrics import soft_tanimoto_distance

from SMILES_decoder_module.fingerprint import FP_BITS
from SMILES_decoder_module.generate import MSGPTDecoder, supports_formula
from .analog_fingerprint import FORMULA_COUNT, NEIGHBORS, STUDENT, decode_arm
from .casmi_library_benchmark import DATA
from .casmi_scoring import RANK_LIMIT, connectivity_key
from .finetune_data import LABEL, write_json
from .finetune_mist import atomic_save
from .msgpt_input_audit import bit_counts
from .native_mist import feature_batch
from .peak_group_data import SEED, rows_at, sources
from .peak_group_mist import load_model
from .wide_native_lock import run_lock


LOSSES = ("tanimoto", "balanced_bce", "recall_tversky", "missing_bits")
THRESHOLDS = (0.15, 0.25, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.72, 0.80,
              0.85, 0.90, 0.94, 0.97, 0.985, 0.995)
REFERENCE = Path("experiments/results/analog_fp_smoke_buddy_formulas/molecules.json")


def now():
    return datetime.now(timezone.utc)


class HintMIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = load_model()[0].base.backbone
        width = self.backbone.cls.shape[-1]
        self.hints = nn.Linear(FP_BITS, 128, bias=False)
        self.context = nn.Sequential(nn.LayerNorm(width + 128), nn.Linear(width + 128, 256), nn.GELU())
        self.correction = nn.Linear(256, FP_BITS)
        self.hint_gain = nn.Parameter(torch.full((FP_BITS,), 8.0))
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, inputs, support):
        p, details = self.backbone(inputs)
        raw = p.float().logit(eps=1e-5)
        context = self.context(torch.cat((details["summary"], self.hints(support)), dim=1))
        adjusted = raw + self.correction(context).float() + self.hint_gain * support
        return adjusted, raw

    def make_optimizer(self):
        self.backbone.requires_grad_(False)
        self.backbone.blocks[-2:].requires_grad_(True)
        self.backbone.decoder.requires_grad_(True)
        self.backbone.unfolding_residuals.requires_grad_(True)
        head = [p for name, p in self.named_parameters() if not name.startswith("backbone.")]
        backbone = [p for p in self.backbone.parameters() if p.requires_grad]
        return torch.optim.AdamW([dict(params=head, lr=2e-4), dict(params=backbone, lr=1e-5)],
                                 weight_decay=0.01, fused=True)


def group_average(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def fingerprint_loss(name, logits, raw, support, target):
    p = logits.sigmoid()
    tanimoto = soft_tanimoto_distance(p, target).mean()
    if name == "tanimoto":
        return tanimoto
    positive = target.bool()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    balanced = 0.5 * (group_average(bce, positive) + group_average(bce, ~positive))
    if name == "balanced_bce":
        return 0.5 * tanimoto + 0.5 * balanced
    if name == "recall_tversky":
        tp = (p * target).sum(dim=1)
        fp = (p * (1 - target)).sum(dim=1)
        fn = ((1 - p) * target).sum(dim=1)
        tversky = 1 - ((tp + 1e-6) / (tp + 0.30 * fp + 0.70 * fn + 1e-6)).mean()
        return 0.8 * tversky + 0.2 * balanced
    missing = positive & (raw.detach() < np.log(0.60 / 0.40))
    hint_decoys = ~positive & (support > 0)
    focused = (0.40 * group_average(bce, missing) + 0.15 * group_average(bce, positive & ~missing)
               + 0.25 * group_average(bce, hint_decoys) + 0.20 * group_average(bce, ~positive & ~hint_decoys))
    return 0.60 * tanimoto + 0.40 * focused


class HintData:
    def __init__(self, source, paths):
        self.source = source
        self.paths = set()
        self.indices = np.empty(0, dtype=np.int64)
        self.hints = np.empty((0, FP_BITS), dtype=np.float16)
        self.extend(paths)

    def extend(self, paths):
        paths = [path for path in paths if path not in self.paths]
        if not paths:
            return 0
        shards = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                shards.append((data["indices"], data["hints"]))
        indices = np.concatenate([self.indices, *(shard[0] for shard in shards)])
        if len(np.unique(indices)) != len(indices):
            raise ValueError("Training cache contains repeated source reading IDs.")
        added = len(indices) - len(self.indices)
        self.indices = indices
        self.hints = np.concatenate([self.hints, *(shard[1] for shard in shards)])
        self.paths.update(paths)
        return added

    def __len__(self):
        return len(self.indices)

    def subset(self, positions):
        result = HintData.__new__(HintData)
        result.source = self.source
        result.indices, result.hints = self.indices[positions], self.hints[positions]
        return result

    def batch(self, i):
        indices = self.indices[i]
        rows = self.source.data["spectra"][indices]
        inputs = feature_batch(rows, "cuda")
        precursor = self.source.data["precursor"][indices]
        precursor = np.where(np.isfinite(precursor) & (precursor > 0), precursor, 0)
        inputs += (torch.as_tensor(precursor, device="cuda"),
                   torch.as_tensor(self.source.adduct[indices], device="cuda"))
        support = torch.as_tensor(self.hints[i], device="cuda", dtype=torch.float32)
        target = torch.as_tensor(np.unpackbits(rows["target"], axis=1), device="cuda", dtype=torch.float32)
        return inputs, support, target


@torch.inference_mode()
def probabilities(model, data, batch):
    model.eval()
    probs, labels = [], []
    for start in range(0, len(data), batch):
        indices = np.arange(start, min(start + batch, len(data)))
        inputs, support, target = data.batch(indices)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(inputs, support)
        probs.append(logits.sigmoid().cpu().numpy())
        labels.append(target.bool().cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels)


def validate(model, validation, batch):
    p, labels = probabilities(model, validation, batch)
    best = None
    for threshold in THRESHOLDS:
        metrics = bit_counts(p > threshold, labels)
        precision, recall = metrics["precision"], metrics["recall"]
        f2 = 5 * precision * recall / max(1e-9, 4 * precision + recall)
        score = 0.7 * metrics["tanimoto"] + 0.3 * f2
        if best is None or score > best["score"]:
            best = dict(score=score, threshold=threshold, f2=f2, **metrics)
    return best


def new_model():
    torch.manual_seed(SEED)
    return HintMIST().cuda()


def checkpoint(model, path, objective, metrics, step):
    atomic_save(dict(model=model.state_dict(), loss=objective, validation=metrics, step=step,
                     architecture="library_hint_peak_mist"), path)


def additional_paths(output):
    path = output / "extra_data.json"
    return [output / f"{name}.npz" for name in sorted(json.loads(path.read_text()))] if path.exists() else []


def snapshot(output):
    saved = torch.load(output / "resume.pt", map_location="cpu", mmap=True, weights_only=True)
    path = output / f"snapshot_{saved['step']:07d}.pt"
    if not path.exists():
        atomic_save(dict(model=saved["model"], loss=saved["loss"], step=saved["step"],
                         training_readings=saved.get("training_readings", 30000),
                         architecture="library_hint_peak_mist"), path)
    print(f"Saved training snapshot {path.name}", flush=True)


def expansion_learning_rates(optimizer):
    for group, floor in zip(optimizer.param_groups, (6e-5, 3e-6), strict=True):
        group["lr"] = max(group["lr"], floor)


def train(output, objective, data, validation, args, end, best_path, *,
          updates=None, warm_start=None, resume=False):
    model = new_model()
    optimizer = model.make_optimizer()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.6, patience=3, threshold=1e-4, min_lr=[2e-5, 1e-6]
    ) if resume else None
    step, epoch, cursor = 0, 0, 0
    resume_path = output / "resume.pt"
    if resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", mmap=True, weights_only=True)
        if saved["loss"] != objective:
            raise ValueError("Resume checkpoint has a different loss objective.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        expanded = len(data) > saved.get("training_readings", args.original_training_size)
        if "scheduler" in saved and not expanded:
            scheduler.load_state_dict(saved["scheduler"])
        step, epoch, cursor = (saved[name] for name in ("step", "epoch", "cursor"))
        if expanded:
            epoch, cursor = epoch + 1, 0
            expansion_learning_rates(optimizer)
            print(f"Resumed step {step:,} with {len(data):,} diverse training readings", flush=True)
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    elif warm_start:
        payload = torch.load(warm_start, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(payload["model"])
        del payload

    initial = validate(model, validation, args.batch_size)
    best = initial
    if resume and best_path.exists():
        payload = torch.load(best_path, map_location="cpu", mmap=True, weights_only=True)
        best = payload["validation"]
        del payload
    else:
        checkpoint(model, best_path, objective, best, step)
    print(f"{objective} starting validation {initial}", flush=True)
    since = monotonic()
    last_report, last_state = since, since
    next_validation = step + (args.pilot_validation_steps if updates is not None else args.validation_steps)
    order = np.random.default_rng(SEED + epoch).permutation(len(data))
    model.train()
    while now() < end and (updates is None or step < updates):
        if cursor >= len(data):
            epoch, cursor = epoch + 1, 0
            order = np.random.default_rng(SEED + epoch).permutation(len(data))
        positions = order[cursor:cursor + args.batch_size]
        inputs, support, target = data.batch(positions)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, raw = model(inputs, support)
        loss = fingerprint_loss(objective, logits, raw, support, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step, cursor = step + 1, cursor + len(positions)
        if step >= next_validation:
            metric = validate(model, validation, args.batch_size)
            if scheduler:
                scheduler.step(metric["score"])
            if metric["score"] > best["score"]:
                best = metric
                checkpoint(model, best_path, objective, best, step)
            print(f"{objective} step {step:,} validation {metric}", flush=True)
            next_validation += args.pilot_validation_steps if updates is not None else args.validation_steps
            model.train()
        if step == 1 or monotonic() - last_report >= 60:
            if resume and args.include_additional and data.extend(additional_paths(output)):
                epoch, cursor = epoch + 1, 0
                order = np.random.default_rng(SEED + epoch).permutation(len(data))
                expansion_learning_rates(optimizer)
                scheduler.best, scheduler.num_bad_epochs = best["score"], 0
                print(f"Step {step:,}: incorporated new hints for {len(data):,} total readings", flush=True)
            state = dict(stage="full_training" if resume else "loss_comparison", loss=objective,
                         step=step, epoch=epoch, loss_value=float(loss.detach()), best_validation=best,
                         training_readings=len(data),
                         learning_rates=[group["lr"] for group in optimizer.param_groups],
                         updated=now().isoformat(), deadline=args.deadline.isoformat())
            write_json(output / "status.json", state)
            print(state, flush=True)
            last_report = monotonic()
        if resume and monotonic() - last_state >= 300:
            atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), loss=objective,
                             step=step, epoch=epoch, cursor=cursor, cpu_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(), training_readings=len(data)), resume_path)
            last_state = monotonic()
    final = validate(model, validation, args.batch_size)
    if final["score"] > best["score"]:
        best = final
        checkpoint(model, best_path, objective, best, step)
    summary = dict(loss=objective, steps=step, epochs=epoch, seconds=round(monotonic() - since, 1),
                   initial=initial, final=final, best=best)
    print(summary, flush=True)
    return summary


def decode(model_path, data, rows, args, output, label, *, threshold=None):
    model = new_model()
    payload = torch.load(model_path, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(payload["model"])
    p, truth = probabilities(model, data, args.batch_size)
    if threshold is None:
        threshold = payload["validation"]["threshold"]
    bits = p > threshold
    del model, payload
    torch.cuda.empty_cache()
    decoder = MSGPTDecoder("cuda", STUDENT)
    decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=8, prefix_attention=True)
    order = sorted(range(len(rows)), key=lambda i: not rows[i].get("neighbors"))
    prompts = [(i, rows[i]["formulas"][slot % len(rows[i]["formulas"])], None)
               for i in order if rows[i]["formulas"] for slot in range(FORMULA_COUNT) for _ in range(NEIGHBORS)]
    generated = decode_arm(decoder, label, bits, prompts, rows, query_fingerprints=True)
    ranks = [item["rank"] for item in generated]
    hits = [rank for rank in ranks if rank and rank <= RANK_LIMIT]
    report = dict(molecules=len(rows), threshold=threshold, mrr_at_25=sum(1 / rank for rank in hits) / len(rows),
                  exact_at_25=len(hits), exact_at_1=ranks.count(1), draws=sum(item["draws"] for item in generated),
                  fingerprint=bit_counts(bits, truth))
    if output:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "summary.json", report)
        write_json(output / "molecules.json", [
            dict(source_row=row["source_row"], key=row["key"], formulas=row["formulas"], **item)
            for row, item in zip(rows, generated, strict=True)
        ])
    print(f"{label}: {report}", flush=True)
    return report


def calibrate_decoder(output, checkpoint_path, validation, args, winner):
    path = output / "confirmation" / winner / "molecules.json"
    if not path.exists() or args.deadline - now() < timedelta(minutes=6):
        return None
    rows = json.loads(path.read_text())
    by_source = {int(i): j for j, i in enumerate(validation.source.data["source_rows"][validation.indices])}
    sample = validation.subset([by_source[row["source_row"]] for row in rows])
    payload = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    threshold = payload["validation"]["threshold"]
    del payload
    center = math.log(threshold / (1 - threshold))
    candidates = [threshold, *(1 / (1 + math.exp(-(center + shift))) for shift in (0.70, -0.70))]
    scores = []
    for candidate in candidates:
        if args.deadline - now() < timedelta(minutes=3):
            break
        scores.append(decode(checkpoint_path, sample, rows, args, None, "validation_threshold",
                             threshold=candidate))
        torch.cuda.empty_cache()
    if scores:
        best = max(scores, key=lambda result: result["mrr_at_25"])
        write_json(output / "validation_generation.json", dict(selected=best["threshold"], scores=scores))
        return best["threshold"]
    return None


def wait_for(path, end):
    while not path.exists():
        if now() >= end:
            raise TimeoutError(f"Timed out waiting for {path.name}")
        sleep(15)


def compare_snapshots(args):
    output = args.output
    wait_for(output / "evaluation" / "summary.json", args.deadline - timedelta(minutes=7))
    winner = json.loads((output / "loss_confirmation.json").read_text())["winner"]
    data = sources()
    validation = HintData(data["validation"], [output / "validation.npz"])
    rows = json.loads((output / "confirmation" / winner / "molecules.json").read_text())
    by_source = {int(i): j for j, i in enumerate(validation.source.data["source_rows"][validation.indices])}
    sample = validation.subset([by_source[r["source_row"]] for r in rows])
    candidates = [output / "selected.pt", *sorted(output.glob("snapshot_*.pt"))[-3:]]
    scores = []
    for path in candidates:
        if args.deadline - now() < timedelta(minutes=4):
            break
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model = new_model()
        model.load_state_dict(saved["model"])
        metrics = validate(model, validation, args.batch_size)
        step = saved["step"]
        training_readings = saved.get("training_readings")
        del saved, model
        torch.cuda.empty_cache()
        result = decode(path, sample, rows, args, None, path.stem, threshold=metrics["threshold"])
        result.update(checkpoint=path.name, step=step, training_readings=training_readings, validation=metrics)
        scores.append(result)
        torch.cuda.empty_cache()
    if not scores:
        raise RuntimeError("No trained checkpoint completed structure validation.")
    best = max(scores, key=lambda item: (item["mrr_at_25"], item["validation"]["score"]))
    fitted = torch.load(output / best["checkpoint"], map_location="cpu", mmap=True, weights_only=True)
    fitted["validation"] = best["validation"]
    selected = output / "best_structure.pt"
    atomic_save(fitted, selected)
    report = dict(selected=best["checkpoint"], step=best["step"], validation=scores)
    write_json(output / "checkpoint_comparison.json", report)
    del fitted
    cutoff = calibrate_decoder(output, selected, validation, args, winner)
    if cutoff is not None:
        fitted = torch.load(selected, map_location="cpu", weights_only=True)
        fitted["inference_threshold"] = cutoff
        atomic_save(fitted, selected)
        del fitted
    test = HintData(data["test"], [output / "test.npz"])
    test_rows = json.loads(REFERENCE.read_text())
    assert np.array_equal(data["test"].data["source_rows"][test.indices], [r["source_row"] for r in test_rows])
    decode(selected, test, test_rows, args, output / "best_structure_evaluation", "best_structure_mist", threshold=cutoff)


def confirmation(args):
    """Check the loss decision on a larger validation cohort with inferred formulas."""
    from .buddy_formula import DEFAULT_BUDDY_DATA, annotate, infer_buddy_formulas
    from .casmi_formula import formula_catalogue

    output = args.output
    wait_for(output / "loss_comparison.json", args.pilot_end - timedelta(minutes=10))
    initial = json.loads((output / "loss_comparison.json").read_text())
    data = sources()
    validation = HintData(data["validation"], [output / "validation.npz"])
    pilot = HintData(data["train"], [output / "pilot.npz"])
    columns = [LABEL, "molecular_formula", "precursor_mz", "adduct", "ionization_mode",
               "ms2_mzs", "ms2_normalized_intensities", "instrument_type", "collision_energy_ev"]
    labels = rows_at(data["validation"], validation.indices, columns)
    order = np.random.default_rng(SEED).permutation(len(labels))
    screened = set()
    positions = []
    for index in order:
        key = connectivity_key(labels[index][LABEL])
        if not key or key in screened or not supports_formula(labels[index]["molecular_formula"]):
            continue
        screened.add(key)
        positions.append(index)
    # Use molecules beyond the first validation decode for the confirmation.
    positions = positions[48:48 + args.validation_decode_size]
    sample = validation.subset(positions)
    measured = [labels[i] for i in positions]
    evidence = annotate(measured, args.buddy_data_dir or DEFAULT_BUDDY_DATA)
    catalogue = formula_catalogue(DATA, row_indices=np.sort(data["train"].data["source_rows"][pilot.indices]))
    rows = []
    for index, reading, hints in zip(positions, measured, evidence, strict=True):
        source_row = int(data["validation"].data["source_rows"][validation.indices[index]])
        ranked = infer_buddy_formulas([reading], [hints], catalogue, 3, 3)
        rows.append(dict(source_row=source_row, key=connectivity_key(reading[LABEL]),
                         formulas=[item["formula"] for item in ranked["formula_candidates"]],
                         truth_formula=reading["molecular_formula"]))
    confirmed = {}
    confirmation_dir = output / "confirmation"
    confirmation_dir.mkdir(exist_ok=True)
    for loss in initial["losses"]:
        if args.pilot_end - now() <= timedelta(minutes=3):
            raise TimeoutError("Confirmation did not finish within the pilot window.")
        # The first screen can favor well-calibrated losses. Fit every arm again with the same
        # update budget and wider cutoffs so heavily weighted BCE can be fairly calibrated.
        path = output / f"confirmed_{loss}.pt"
        trained = train(confirmation_dir, loss, pilot, validation, args, args.pilot_end - timedelta(minutes=6),
                        path, updates=args.pilot_updates)
        torch.cuda.empty_cache()
        confirmed[loss] = decode(path, sample, rows, args, confirmation_dir / loss, f"confirmation_{loss}")
        confirmed[loss]["training"] = trained
        torch.cuda.empty_cache()
    winner = max(confirmed, key=lambda name: (confirmed[name]["mrr_at_25"],
                                             confirmed[name]["training"]["best"]["score"]))
    report = dict(molecules=len(rows), winner=winner, prior_winner=initial["winner"],
                  true_formula_in_top_3=sum(r["truth_formula"] in r["formulas"] for r in rows), losses=confirmed)
    write_json(output / "loss_confirmation.json", report)
    print(f"Confirmed loss {winner}: {report}", flush=True)


def run(args):
    output = args.output
    pilot_end = args.pilot_end
    training_end = args.deadline - timedelta(minutes=args.eval_minutes)
    write_json(output / "status.json", dict(stage="waiting_for_data", deadline=args.deadline.isoformat()))
    wait_for(output / "pilot_ready.json", pilot_end)
    data = sources()
    pilot = HintData(data["train"], [output / "pilot.npz"])
    validation = HintData(data["validation"], [output / "validation.npz"])
    comparison_path = output / "loss_comparison.json"
    if not comparison_path.exists():
        partial = output / "pilot_progress.json"
        records = json.loads(partial.read_text()) if partial.exists() else {}
        for index, name in enumerate(LOSSES):
            if name in records:
                continue
            # Divide the remaining pilot window fairly while protecting validation decode time.
            remaining = (pilot_end - timedelta(minutes=8) - now()).total_seconds()
            if remaining < 120:
                break
            finish = now() + timedelta(seconds=remaining / (len(LOSSES) - index))
            records[name] = train(output, name, pilot, validation, args, finish, output / f"pilot_{name}.pt",
                                  updates=args.pilot_updates)
            write_json(partial, records)
            torch.cuda.empty_cache()
        if not records:
            raise RuntimeError("No loss arm completed.")
        if pilot_end - now() > timedelta(minutes=3):
            labels = rows_at(data["validation"], validation.indices, [LABEL, "molecular_formula"])
            unique = set()
            validation_rows, positions = [], []
            for i in np.random.default_rng(SEED).permutation(len(labels)):
                row = labels[i]
                key, formula = connectivity_key(row[LABEL]), row["molecular_formula"]
                if not key or key in unique or not supports_formula(formula):
                    continue
                unique.add(key)
                positions.append(i)
                validation_rows.append(dict(key=key, formulas=[formula]))
                if len(positions) == args.validation_decode_size:
                    break
            validation_sample = validation.subset(positions)
            for name in records:
                if pilot_end - now() <= timedelta(minutes=2):
                    break
                records[name]["known_formula_structure"] = decode(output / f"pilot_{name}.pt",
                    validation_sample, validation_rows, args, None, f"pilot_{name}")
                torch.cuda.empty_cache()
        finalists = [name for name in records if "known_formula_structure" in records[name]]
        winner = max(finalists or records, key=lambda name: (
            records[name].get("known_formula_structure", {}).get("mrr_at_25", 0), records[name]["best"]["score"]))
        write_json(comparison_path, dict(winner=winner, trial_readings=len(pilot), validation_readings=len(validation),
                                         selection="known-formula validation structure MRR@25, then fingerprint score",
                                         losses=records))
        print(f"Selected loss {winner}", flush=True)
    else:
        winner = json.loads(comparison_path.read_text())["winner"]

    confirmation_path = output / "loss_confirmation.json"
    warm_start = output / f"pilot_{winner}.pt"
    if args.require_confirmation:
        write_json(output / "status.json", dict(stage="waiting_for_confirmation", updated=now().isoformat(),
                                               deadline=args.deadline.isoformat()))
        wait_for(confirmation_path, min(training_end, pilot_end))
    if confirmation_path.exists() and not (output / "resume.pt").exists():
        winner = json.loads(confirmation_path.read_text())["winner"]
        warm_start = output / f"confirmed_{winner}.pt"
    elif (output / "resume.pt").exists():
        payload = torch.load(output / "resume.pt", map_location="cpu", mmap=True, weights_only=True)
        winner = payload["loss"]
        del payload
    if not (output / "data.json").exists():
        write_json(output / "status.json", dict(stage="waiting_for_full_data", winner=winner,
                                               updated=now().isoformat(), deadline=args.deadline.isoformat()))
        wait_for(output / "data.json", min(training_end, pilot_end + timedelta(minutes=8)))
    schedule_path = output / "full_schedule.json"
    if schedule_path.exists():
        end = min(training_end, datetime.fromisoformat(json.loads(schedule_path.read_text())["training_end"]))
    else:
        began = now()
        end = min(training_end, began + timedelta(hours=args.full_hours))
        write_json(schedule_path, dict(training_start=began.isoformat(), training_end=end.isoformat(),
                                       deadline=args.deadline.isoformat()))
    training_paths = [output / "pilot.npz", output / "train.npz"]
    original_manifest = json.loads((output / "data.json").read_text())
    args.original_training_size = sum(original_manifest[k]["readings"] for k in ("pilot", "train"))
    if args.include_additional:
        training_paths.extend(additional_paths(output))
    training = HintData(data["train"], training_paths)
    selected = output / "selected.pt"
    if now() < end:
        full = train(output, winner, training, validation, args, end, selected, warm_start=warm_start, resume=True)
        write_json(output / "training_summary.json", dict(readings=len(training), **full))
    test = HintData(data["test"], [output / "test.npz"])
    rows = json.loads(REFERENCE.read_text())
    assert np.array_equal(data["test"].data["source_rows"][test.indices], [r["source_row"] for r in rows])
    write_json(output / "status.json", dict(stage="evaluating", winner=winner, updated=now().isoformat()))
    torch.cuda.empty_cache()
    model_path = selected if selected.exists() else warm_start
    threshold = calibrate_decoder(output, model_path, validation, args, winner)
    decode(model_path, test, rows, args, output / "evaluation", "trained_library_mist", threshold=threshold)
    write_json(output / "status.json", dict(stage="complete", winner=winner, updated=now().isoformat()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=datetime.fromisoformat)
    parser.add_argument("--pilot-end", required=True, type=datetime.fromisoformat)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pilot-updates", type=int, default=900)
    parser.add_argument("--pilot-validation-steps", type=int, default=225)
    parser.add_argument("--validation-steps", type=int, default=2000)
    parser.add_argument("--validation-decode-size", type=int, default=48)
    parser.add_argument("--confirm-losses", action="store_true")
    parser.add_argument("--require-confirmation", action="store_true")
    parser.add_argument("--buddy-data-dir", type=Path)
    parser.add_argument("--include-additional", action="store_true")
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--compare-snapshots", action="store_true")
    parser.add_argument("--full-hours", type=float, default=3.5)
    parser.add_argument("--eval-minutes", type=float, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        snapshot(args.output)
        raise SystemExit(0)
    if args.compare_snapshots:
        with run_lock(args.output / "comparison.lock"):
            compare_snapshots(args)
        raise SystemExit(0)
    with run_lock(args.output / ("confirmation.lock" if args.confirm_losses else "training.lock")):
        try:
            if args.confirm_losses:
                write_json(args.output / "confirmation_status.json", dict(stage="running", updated=now().isoformat()))
                confirmation(args)
                write_json(args.output / "confirmation_status.json", dict(stage="complete", updated=now().isoformat()))
            else:
                run(args)
        except Exception as error:
            name = "confirmation_status.json" if args.confirm_losses else "status.json"
            write_json(args.output / name, dict(stage="failed", error=f"{type(error).__name__}: {error}",
                                                updated=now().isoformat()))
            raise

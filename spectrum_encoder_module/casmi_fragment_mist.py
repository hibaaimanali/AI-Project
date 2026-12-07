"""Train a peak-supervised MIST ranker on formula-disjoint CASMI splits."""

import argparse
import ctypes
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mist.metrics import soft_tanimoto_distance
from torch import nn
from torch.nn import functional as F

from .casmi_encoder_benchmark import LOCAL_MIST, PeakMist
from .casmi_fragment_data import CANDIDATES, ELEMENTS, PEAK_TARGETS, PPM, SEED, element_counts, prepare, prepare_full
from .casmi_formula import _fragment_score, _fragments, format_formula
from .casmi_library_benchmark import ARTIFACTS, CACHE, measure
from .data import clean_peaks
from .finetune_data import write_json
from .finetune_mist import atomic_save
from .native_mist import INPUT_DTYPE, MAX_PEAKS, feature_batch
from .native_mist_data import identity
from .wide_native_lock import run_lock
from .wide_native_train import BatchStream


DEFAULT_OUT = ARTIFACTS / "casmi_fragment_mist_3h30"


class FragmentMist(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        width = backbone.cls.shape[-1]
        elements = len(ELEMENTS)
        self.peak_projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.GELU())
        self.fragment_counts = nn.Linear(96, elements)
        self.fragment_motifs = nn.Linear(96, 4096)
        nn.init.constant_(self.fragment_motifs.bias, -4.6)
        self.peak_compatibility = nn.Linear(96, 48)
        self.summary_projection = nn.Linear(width, 48)
        self.formula_embedding = nn.Sequential(nn.Linear(elements, 48), nn.GELU(), nn.Linear(48, 48))
        self.overflow_weight = nn.Parameter(torch.zeros(elements))
        self.ranker = nn.Sequential(nn.Linear(4, 48), nn.GELU(), nn.Linear(48, 1))
        nn.init.zeros_(self.ranker[-1].weight)
        nn.init.zeros_(self.ranker[-1].bias)

    def forward(self, inputs, counts, features, *, fragment_targets=False):
        fingerprint, evidence = self.backbone(inputs, return_peaks=True)
        peaks = self.peak_projection(evidence["peaks"])
        peak_counts = F.softplus(self.fragment_counts(peaks))
        candidate_counts = counts.float().log1p()
        formula = self.formula_embedding(candidate_counts)
        summary = self.summary_projection(evidence["summary"])
        summary_score = (summary[:, None] * formula).sum(-1) / math.sqrt(formula.shape[-1])
        local_score = torch.bmm(formula, self.peak_compatibility(peaks).transpose(1, 2)) / math.sqrt(formula.shape[-1])
        overflow = F.relu(peak_counts[:, None] - candidate_counts[:, :, None])
        overflow = (overflow * self.overflow_weight.sigmoid()).mean(-1)
        strength = inputs[1][:, :peaks.shape[1]].masked_fill(inputs[2][:, :peaks.shape[1]], 0)
        weights = strength / strength.sum(1, keepdim=True).clamp_min(1e-8)
        fragment_score = ((local_score - overflow) * weights[:, None]).sum(-1)
        residual = self.ranker(torch.cat((features, summary_score[..., None], fragment_score[..., None]), dim=-1)).squeeze(-1)
        scores = heuristic(features) + residual
        motifs = self.fragment_motifs(peaks[:, :PEAK_TARGETS]) if fragment_targets else None
        return fingerprint, scores, peak_counts[:, :PEAK_TARGETS], motifs


def heuristic(features):
    return 0.46 * torch.exp(-features[..., 0] * (PPM / 12)) + 0.42 * features[..., 1]


class Spectra:
    def __init__(self, path, adducts):
        if path.is_dir():
            self.data = {file.stem: np.load(file, mmap_mode="r", allow_pickle=False) for file in path.glob("*.npy")}
            self.adduct = self.data["adduct"].astype(np.int64)
        else:
            with np.load(path, allow_pickle=False) as cache:
                self.data = {key: cache[key] for key in cache.files}
            self.adduct = np.array([adducts.get(name, 0) for name in self.data["adduct"]], dtype=np.int64)

    def __len__(self):
        return len(self.adduct)

    def batch(self, indices, device, *, fragments=False):
        records = self.data["spectra"][indices]
        inputs = feature_batch(records, device)

        def tensor(name):
            return torch.as_tensor(self.data[name][indices], device=device)

        precursor = tensor("precursor")
        inputs += (torch.where(torch.isfinite(precursor) & (precursor > 0), precursor, 0),
                   torch.as_tensor(self.adduct[indices], device=device))
        packed = np.unpackbits(records["target"], axis=-1)
        data = dict(inputs=inputs, counts=tensor("counts"), features=tensor("features"), mask=tensor("mask"),
                    label=tensor("label"), fingerprint=torch.as_tensor(packed, dtype=torch.float32, device=device))
        if fragments:
            width = min(PEAK_TARGETS, inputs[0].shape[1])
            data["fragment_mask"] = tensor("fragment_mask")[:, :width]
            data["fragment_counts"] = tensor("fragment_counts")[:, :width]
            common = np.unpackbits(self.data["common"][indices, :width], axis=-1)
            possible = np.unpackbits(self.data["possible"][indices, :width], axis=-1)
            data["motifs"] = torch.as_tensor(common + possible, device=device).float().mul_(0.5)
        return data


def rank_scores(scores, mask):
    return scores.float().masked_fill(~mask, -1e4)


def reciprocal_rank_loss(scores, mask, labels):
    """Weight each positive/decoy comparison by the change in reciprocal rank."""
    known = labels >= 0
    target = labels.clamp_min(0)[:, None]
    with torch.no_grad():
        order = scores.masked_fill(~mask, -torch.inf).argsort(dim=1, descending=True, stable=True)
        inverse_rank = (order.argsort(dim=1) + 1).float().reciprocal()
        target_rank = inverse_rank.gather(1, target)
        weights = (inverse_rank - target_rank).abs() * mask * known[:, None]
    margins = scores.gather(1, target) - scores
    penalty = F.softplus(-margins) * weights
    return (penalty.sum(1) / weights.sum(1).clamp_min(1)).sum() / known.sum().clamp_min(1)


def objective(model, batch, joint, *, rr_weight=0.0):
    fingerprint, scores, counts, motifs = model(batch["inputs"], batch["counts"], batch["features"], fragment_targets=joint)
    scores = rank_scores(scores, batch["mask"])
    known = batch["label"] >= 0
    rank = F.cross_entropy(scores, batch["label"], ignore_index=-1, reduction="sum") / known.sum().clamp_min(1)
    if rr_weight:
        rank = rank + rr_weight * reciprocal_rank_loss(scores, batch["mask"], batch["label"])
    if not joint:
        return rank, rank.detach(), torch.zeros_like(rank), torch.zeros_like(rank), torch.zeros_like(rank)
    mask = batch["fragment_mask"]
    count_loss = F.smooth_l1_loss(counts.float(), batch["fragment_counts"].float().log1p(), reduction="none").mean(-1)
    count_loss = (count_loss * mask).sum() / mask.sum().clamp_min(1)
    # Exclude peaks with a formula match but no retained Morgan environments.
    motif_mask = mask & batch["motifs"].any(dim=-1)
    motif_loss = soft_tanimoto_distance(motifs.float().sigmoid().flatten(0, 1), batch["motifs"].flatten(0, 1)).reshape_as(mask)
    motif_loss = (motif_loss * motif_mask).sum() / motif_mask.sum().clamp_min(1)
    fp_loss = soft_tanimoto_distance(fingerprint.float(), batch["fingerprint"]).mean()
    total = rank + 0.5 * fp_loss + 0.5 * count_loss + 0.25 * motif_loss
    return total, rank.detach(), fp_loss.detach(), count_loss.detach(), motif_loss.detach()


@torch.inference_mode()
def evaluate(model, spectra, device, step_size, threshold, orders_path=None, *, indices=None,
             formula_support=None, prior_weight=0.1):
    model.eval()
    if indices is None:
        indices = np.arange(len(spectra))
    ranks, baseline, orders, heuristic_orders = [], [], [], []
    prior_ranks, absent = [], []
    fingerprint_totals = np.zeros(5)
    candidate_counts = spectra.data["mask"][indices].sum(axis=1)

    @lru_cache(maxsize=65536)
    def support_for(counts):
        formula = format_formula(dict(zip(ELEMENTS, counts, strict=True)))
        return formula_support.get(formula, 0.0)

    for start in range(0, len(indices), step_size):
        selection = indices[start:start + step_size]
        batch = spectra.batch(selection, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            probability, logits, _, _ = model(batch["inputs"], batch["counts"], batch["features"])
        arms = [(logits, ranks, orders), (heuristic(batch["features"]), baseline, heuristic_orders)]
        if formula_support is not None:
            mask = spectra.data["mask"][selection]
            bonus = np.zeros(mask.shape, dtype=np.float32)
            bonus[mask] = [support_for(tuple(map(int, counts))) for counts in spectra.data["counts"][selection][mask]]
            labels = spectra.data["label"][selection]
            absent.extend((labels >= 0) & (bonus[np.arange(len(labels)), labels.clip(min=0)] == 0))
            arms.append((logits.float() + prior_weight * torch.as_tensor(bonus, device=device), prior_ranks, None))
        for raw, target, saved_order in arms:
            order = rank_scores(raw, batch["mask"]).argsort(descending=True, stable=True)
            positions = (order == batch["label"][:, None]).nonzero()[:, 1]
            result = np.full(len(order), CANDIDATES + 1)
            result[(batch["label"] >= 0).cpu().numpy()] = positions.cpu().numpy() + 1
            target.extend(result)
            if orders_path is not None and saved_order is not None:
                selected = order[:, :3]
                selected = selected.masked_fill(~batch["mask"].gather(1, selected), -1)
                saved_order.append(selected.cpu().numpy())
        pred = probability > threshold
        truth = batch["fingerprint"].bool()
        overlap = (pred & truth).sum(1)
        predicted_bits, true_bits = pred.sum(1), truth.sum(1)
        union = predicted_bits + true_bits - overlap
        fingerprint_totals += torch.stack((overlap / union.clamp_min(1), overlap / predicted_bits.clamp_min(1),
                                           overlap / true_bits.clamp_min(1), predicted_bits, true_bits)).sum(1).cpu().numpy()

    def scores(ranks, counts=candidate_counts):
        values = np.asarray(ranks)
        result = {}
        for k in (1, 3, 8):
            hits = int((values <= k).sum())
            emitted = int(np.minimum(counts, k).sum())
            result[f"recall_at_{k}"] = hits / len(values)
            result[f"precision_at_{k}"] = hits / max(emitted, 1)
        result["formula_mrr"] = float(np.where(values <= CANDIDATES, 1 / values, 0).mean())
        return result

    if orders_path is not None:
        np.savez(orders_path, source_rows=spectra.data["source_rows"][indices], model=np.concatenate(orders),
                 heuristic=np.concatenate(heuristic_orders), model_rank=ranks, heuristic_rank=baseline)
    fingerprint_names = ("tanimoto", "precision", "recall", "predicted_bits", "true_bits")
    fingerprint = dict(zip(fingerprint_names, (fingerprint_totals / len(indices)).tolist(), strict=True))
    result = {"spectra": len(indices), "enumeration_recall": float(spectra.data["enumerated"][indices].mean()),
            "shortlist_recall": float((spectra.data["label"][indices] >= 0).mean()), "heuristic": scores(baseline),
            "model": scores(ranks), "fingerprint_tanimoto": fingerprint["tanimoto"], "fingerprint": fingerprint}
    if formula_support is not None:
        result["with_prior"] = scores(prior_ranks)
        absent = np.asarray(absent, dtype=bool)
        if absent.any():
            result["catalogue_absent_in_shortlist"] = {
                "spectra": int(absent.sum()), "model": scores(np.asarray(ranks)[absent], candidate_counts[absent]),
                "with_prior": scores(np.asarray(prior_ranks)[absent], candidate_counts[absent]),
            }
    return result


def build_model(adducts):
    base = torch.load(LOCAL_MIST / "selected.ckpt", map_location="cpu", mmap=True, weights_only=True)
    selected = torch.load(CACHE / "mist" / "selected.pt", map_location="cpu", mmap=True, weights_only=True)
    backbone = PeakMist(base, len(adducts))
    backbone.load_state_dict(selected["model"], strict=True)
    return FragmentMist(backbone), selected["validation"]["threshold"]


class MoleculeFormulaRanker:
    """Score a shared set of formulas against each usable spectrum of a molecule."""

    def __init__(self, checkpoint, backbone, metadata, device):
        self.device = device
        self.adducts = json.loads(metadata.read_text(encoding="utf-8"))["adducts"]
        base = torch.load(backbone, map_location="cpu", mmap=True, weights_only=True)
        self.model = FragmentMist(PeakMist(base, len(self.adducts)))
        trained = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        self.threshold = trained["fingerprint_threshold"]
        self.model.load_state_dict(trained["model"], strict=True)
        self.model.to(device).eval()

    def spectrum_inputs(self, rows):
        records = np.zeros(len(rows), dtype=INPUT_DTYPE)
        positions, precursors, adducts = [], [], []
        for position, row in enumerate(rows):
            peaks = clean_peaks(row, MAX_PEAKS)
            if peaks is None:
                continue
            mz, intensity = peaks
            record = records[len(positions)]
            record["mz"][:len(mz)] = mz
            record["intensity"][:len(mz)] = np.sqrt(intensity)
            record["length"] = len(mz)
            precursor = row["precursor_mz"]
            precursors.append(precursor if precursor is not None and np.isfinite(precursor) and precursor > 0 else 0)
            adducts.append(self.adducts.get(row["adduct"], 0))
            positions.append(position)
        if not positions:
            return positions, None
        inputs = feature_batch(records[:len(positions)], self.device)
        return positions, (*inputs, torch.tensor(precursors, dtype=torch.float32, device=self.device),
                           torch.tensor(adducts, dtype=torch.int64, device=self.device))

    @torch.inference_mode()
    def __call__(self, rows, hypotheses, limit, support, prior_weight):
        candidates = hypotheses["formula_candidates"]
        supported = [(i, element_counts(item["formula"])) for i, item in enumerate(candidates)]
        supported = [(i, counts) for i, counts in supported if counts is not None]
        if not supported:
            return candidates[:limit]
        indices, counts = zip(*supported, strict=True)
        readings = [(row, mass) for row in rows if (mass := measure(row)[0]) is not None]
        positions, inputs = self.spectrum_inputs([row for row, _ in readings])
        if not positions:
            return candidates[:limit]
        features = []
        for position in positions:
            row, mass = readings[position]
            fragments = _fragments([row])
            features.append([(abs(candidates[i]["neutral_mass"] - mass) / mass * 1e6 / PPM,
                              _fragment_score(candidates[i]["formula"], fragments)) for i in indices])
        counts = torch.as_tensor(np.stack(counts), device=self.device).expand(len(features), -1, -1)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            _, logits, _, _ = self.model(inputs, counts, torch.tensor(features, dtype=torch.float32, device=self.device))
        evidence = torch.tensor([support.get(candidates[i]["formula"], 0.0) for i in indices], device=self.device)
        logits = logits.float().mean(0) + prior_weight * evidence
        order = logits.argsort(descending=True, stable=True).tolist()
        probabilities = logits.softmax(dim=0).tolist()
        ranked = [{**candidates[indices[j]], "score": probabilities[j]} for j in order]
        ranked.extend(item for i, item in enumerate(candidates) if i not in indices)
        return ranked[:limit]


def train(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    budget = args.hours * 3600
    status_base = dict(pid=os.getpid(), training_budget_seconds=budget, smoke=args.smoke, full_split=args.full_split)

    def status(stage, **metrics):
        record = {**status_base, "stage": stage, **metrics}
        write_json(args.output / "training_status.json", record)
        print(json.dumps(record), flush=True)

    status("preparing")
    adducts = json.loads((CACHE / "data.json").read_text())["adducts"]
    directory = args.prepared_data or args.output / "data"
    if args.prepared_data:
        status_base["splits"] = json.loads((directory / "split.json").read_text())["splits"]
    elif args.full_split:
        status_base["splits"] = prepare_full(directory, args.workers, args.smoke, adducts)
    else:
        prepare(args.output, args.train_size, args.validation_size, args.workers, args.smoke)
    suffix = "" if args.full_split else ".npz"
    training, validation, test = [Spectra(directory / f"{name}{suffix}", adducts) for name in ("train", "validation", "test")]
    if not training.data["fragment_mask"].any() or not (training.data["label"] >= 0).any():
        raise ValueError("Training needs both labeled fragment peaks and reachable formulas")
    model, threshold = build_model(adducts)
    seed_checkpoint = args.checkpoint or CACHE / "mist" / "selected.pt"
    if args.checkpoint:
        seed = torch.load(seed_checkpoint, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(seed["model"], strict=True)
        threshold = seed["fingerprint_threshold"]
        del seed
    model.to(device)
    backbone = list(model.backbone.parameters())
    heads = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 2e-5}, {"params": heads, "lr": 2e-4}], fused=True)
    settings = {"seed_checkpoint": identity(seed_checkpoint), "splits": identity(directory / "split.json"),
                "batch_size": args.batch_size, "microbatch": args.microbatch, "budget_seconds": budget, "smoke": args.smoke}
    if args.rr_weight or args.max_updates is not None:
        settings.update(rr_weight=args.rr_weight, max_updates=args.max_updates)
    stream = BatchStream(len(training), args.batch_size, seed=SEED)
    resume = args.output / "resume.pt"
    step, elapsed, best, frozen_done = 0, 0.0, None, args.checkpoint is not None
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("Saved checkpoint belongs to a different training run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        step, elapsed, best, frozen_done = (saved[key] for key in ("step", "elapsed", "best", "frozen_done"))
        del saved
    score_every = 1800
    next_validate = (math.floor(elapsed / score_every) + 1) * score_every
    next_save = elapsed + 600

    def save_resume():
        payload = dict(settings=settings, model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                       elapsed=elapsed, best=best, frozen_done=frozen_done, rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state())
        atomic_save(payload, resume)

    def checkpoint(name, metrics):
        atomic_save(dict(settings=settings, model=model.state_dict(), metrics=metrics, fingerprint_threshold=threshold),
                    args.output / name)

    def validation_result():
        return evaluate(model, validation, device, args.microbatch, threshold)

    stages = args.output / "validation.json"
    history = json.loads(stages.read_text()) if stages.exists() else {}
    start_key = "warm_start" if args.checkpoint else "heuristic_start"
    if start_key not in history:
        history[start_key] = validation_result()
        write_json(stages, history)
    status("training", updates=step, active_seconds=elapsed, validation=history[start_key])
    session_start = step
    frozen_budget = min(600, budget / 4)
    previous_joint = None
    pieces = args.batch_size // args.microbatch
    max_updates = 5 if args.smoke else (args.max_updates or math.inf)
    while step < max_updates and (args.smoke or elapsed < budget):
        joint = args.checkpoint is not None or (step >= 2 if args.smoke else elapsed >= frozen_budget)
        if joint and not frozen_done:
            history["frozen_encoder"] = validation_result()
            checkpoint("frozen_encoder.ckpt", history["frozen_encoder"])
            write_json(stages, history)
            frozen_done = True
        if joint != previous_joint:
            model.train()
            model.backbone.train(joint)
            model.backbone.requires_grad_(joint)
            previous_joint = joint
        began = monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss_values = torch.zeros(5, device=device)
        for indices in np.split(stream.indices(step), pieces):
            batch = training.batch(indices, device, fragments=joint)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                terms = objective(model, batch, joint, rr_weight=args.rr_weight)
            (terms[0] / pieces).backward()
            loss_values += torch.stack([value.detach().float() for value in terms]) / pieces
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        values = loss_values.detach().cpu().tolist()
        elapsed += monotonic() - began
        step += 1
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Nonfinite MIST objective")
        metrics = dict(zip(("loss", "rank_loss", "fingerprint_loss", "fragment_count_loss", "fragment_motif_loss"), values, strict=True))
        done = step >= max_updates or (not args.smoke and elapsed >= budget)
        if step <= session_start + 5 or step % 50 == 0 or done:
            status("training", updates=step, active_seconds=elapsed, spectra_seen=step * args.batch_size,
                   epochs_completed=stream.cursor(step)[0], encoder="joint" if joint else "frozen",
                   grad_norm=float(grad_norm), **metrics)
        if joint and (elapsed >= next_validate or done):
            current = validation_result()
            key = lambda metrics: (metrics["model"]["recall_at_3"], metrics["model"]["formula_mrr"])
            if best is None or key(current) > key(best):
                best = current
                checkpoint("selected.ckpt", best)
            history[f"update_{step}"] = current
            write_json(stages, history)
            status("validated", updates=step, active_seconds=elapsed, validation=current)
            next_validate += score_every
            model.train()
        if done or step == session_start + 5 or elapsed >= next_save:
            save_resume()
            next_save = elapsed + 600

    arms = {}
    initial = ("warm_start", seed_checkpoint) if args.checkpoint else ("frozen_encoder", args.output / "frozen_encoder.ckpt")
    miss_file = directory / "catalogue_misses.npy"
    misses = None
    if miss_file.exists():
        source_rows = np.load(miss_file, allow_pickle=False)
        misses = np.searchsorted(test.data["source_rows"], source_rows)
        if not np.array_equal(test.data["source_rows"][misses], source_rows):
            raise ValueError("Catalogue-miss rows are outside the test set")
    for name, path in (initial, ("peak_supervised", args.output / "selected.ckpt")):
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(payload["model"])
        del payload
        arms[name] = evaluate(model, test, device, args.microbatch, threshold, args.output / f"{name}_test_ranks.npz")
        if misses is not None:
            arms[name]["catalogue_misses"] = evaluate(model, test, device, args.microbatch, threshold, indices=misses)
    write_json(args.output / "test_scores.json", arms)
    status("complete", updates=step, active_seconds=elapsed, test=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--hours", type=float, default=3.5)
    parser.add_argument("--train-size", type=int, default=20000)
    parser.add_argument("--validation-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--full-split", action="store_true", help="Use all rows of the standard CASMI split")
    parser.add_argument("--checkpoint", type=Path, help="Continue an existing peak-supervised MIST checkpoint")
    parser.add_argument("--prepared-data", type=Path, help="Reuse an existing full-split data directory")
    parser.add_argument("--rr-weight", type=float, default=0.0, help="Weight for the reciprocal-rank swap loss")
    parser.add_argument("--max-updates", type=int, help="Cap optimizer updates for a paired comparison")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.train_size, args.validation_size, args.batch_size, args.microbatch = 64, 24, 32, 16
    if min(args.hours, args.train_size, args.validation_size, args.batch_size, args.microbatch, args.workers) <= 0:
        parser.error("Hours, sample counts, batch sizes and workers must be positive")
    if args.batch_size % args.microbatch or args.batch_size > args.train_size:
        parser.error("The microbatch must divide the batch size, and the training sample must cover one batch")
    if not math.isfinite(args.rr_weight) or args.rr_weight < 0:
        parser.error("--rr-weight must be finite and nonnegative")
    if args.prepared_data and (not args.full_split or args.smoke):
        parser.error("--prepared-data requires --full-split and a non-smoke run")
    if args.max_updates is not None and (args.max_updates < 1 or not args.checkpoint or args.smoke):
        parser.error("--max-updates requires a positive update count and a warm-start checkpoint")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("The trainer requires CUDA with bfloat16 support")
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    with run_lock(args.output / "training.lock"):
        train(args)


if __name__ == "__main__":
    main()

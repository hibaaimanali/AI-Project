"""Compare raw and edited GNPS fingerprints with matched MS-GPT draws."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
from rdkit import rdBase
import torch
from torch import nn
from torch.nn import functional as F

from SMILES_decoder_module.fingerprint import FP_BITS
from SMILES_decoder_module.generate import MSGPTDecoder, supports_formula
from .analog_fingerprint_data import NEIGHBORS, STRONG_MATCHES, STRONG_SCORE, TOKEN_SIZE, prepare
from .casmi_formula import format_formula
from .casmi_fragment_mist import ELEMENTS, rank_scores
from .casmi_scoring import RANK_LIMIT, connectivity_key
from .finetune_data import write_json
from .peak_group_data import ROOT, SEED, sources
from .peak_group_mist import HINT_SIZE, load_model
from .wide_native_lock import run_lock


ARMS = ("raw", "edited", "mist")
FORMULA_COUNT = 3
DRAWS_PER_PROMPT = 3
STUDENT = ROOT.parent / "msgpt_layer_distill/kaggle_results/msgpt_distill/reduce_33/student.pt"


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.peaks = nn.Sequential(nn.Linear(TOKEN_SIZE, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.neighbor = nn.Linear(FP_BITS, 128)
        self.shared = nn.Linear(FP_BITS, 32, bias=False)
        self.head = nn.Sequential(nn.Linear(128 + 128 + 32 + 5, 192), nn.LayerNorm(192), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(192, FP_BITS))
        self.fragment_protection = nn.Parameter(torch.tensor(1.0))

    def forward(self, raw, tokens, support, context):
        present = tokens[..., :1].bool()
        peaks = self.peaks(tokens).masked_fill(~present, 0)
        pooled = torch.cat((peaks.sum(1) / present.sum(1).clamp_min(1), peaks.amax(1)), dim=1)
        features = torch.cat((pooled, self.neighbor(raw), self.shared(support), context), dim=1)
        return self.head(features) - self.fragment_protection * support


def load_pairs(path, device):
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: torch.as_tensor(data[name], device=device) for name in ("tokens", "support", "context")}
        query_ids = data["query"]
        for name in ("raw", "target"):
            packed = data[name].reshape(len(query_ids), FP_BITS // 8)
            arrays[name] = torch.as_tensor(np.unpackbits(packed, axis=1), device=device)
    return arrays, query_ids


def pair_batch(arrays, indices):
    return {k: v[indices].float() / 255 if k == "support" else v[indices].float()
            for k, v in arrays.items()}


def flip_loss(logits, raw, target):
    present, wanted = raw.bool(), target.bool()
    loss = F.binary_cross_entropy_with_logits(logits, (present ^ wanted).float(), reduction="none")
    masks = (present & wanted, present & ~wanted, ~present & wanted, ~present & ~wanted)
    return sum((loss * mask).sum() / mask.sum().clamp_min(1) for mask in masks) / len(masks)


@torch.inference_mode()
def probabilities(model, arrays):
    model.eval()
    predictions = []
    for indices in torch.arange(len(arrays["raw"]), device=arrays["raw"].device).split(256):
        batch = pair_batch(arrays, indices)
        batch.pop("target")
        predictions.append(model(**batch).sigmoid())
    return torch.cat(predictions)


def edit(raw, probability, cuts):
    return raw ^ (probability > torch.where(raw, cuts[0], cuts[1]))


def tanimoto(bits, truth):
    return (bits & truth).sum(-1) / (bits | truth).sum(-1).clamp_min(1)


def calibrate(raw, target, probability, query_ids):
    # Give each validation spectrum the same weight, even with different neighbor counts.
    weights = torch.as_tensor(1 / np.bincount(query_ids)[query_ids], device=raw.device, dtype=torch.float32)
    removals = (0.50, 0.65, 0.75, 0.85, 0.93, 0.98, 1.0)
    additions = (0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 1.0)
    best = -1.0
    for remove in removals:
        for add in additions:
            score = float((weights * tanimoto(edit(raw, probability, (remove, add)), target)).sum() / weights.sum())
            if score >= best:
                best, cuts = score, (remove, add)
    return best, cuts


def train(output, minutes, device):
    train_data, train_ids = load_pairs(output / "train.npz", device)
    valid_data, valid_ids = load_pairs(output / "validation.npz", device)
    if not len(train_ids) or not len(valid_ids):
        raise ValueError("Training and validation each require at least one GNPS neighbor pair.")
    raw, target = valid_data["raw"].bool(), valid_data["target"].bool()
    model = Editor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4)
    start = monotonic()
    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, 81):
        model.train()
        losses = []
        for indices in torch.randperm(len(train_ids), device=device).split(192):
            batch = pair_batch(train_data, indices)
            truth = batch.pop("target")
            loss = flip_loss(model(**batch), batch["raw"], truth)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            if monotonic() - start >= minutes * 60:
                break
        score, cuts = calibrate(raw, target, probabilities(model, valid_data), valid_ids)
        row = dict(epoch=epoch, validation_tanimoto=score, thresholds=cuts,
                   loss=float(torch.stack(losses).mean()), seconds=round(monotonic() - start, 1))
        print(f"Editor {row}", flush=True)
        history.append(row)
        if score > best + 1e-5:
            best, best_epoch = score, epoch
            torch.save(dict(model=model.state_dict(), thresholds=cuts), output / "editor.pt")
        if monotonic() - start >= minutes * 60 or epoch - best_epoch >= 8:
            break
    write_json(output / "training.json", dict(train_pairs=len(train_ids), train_spectra=len(np.unique(train_ids)),
                                              validation_pairs=len(valid_ids), best_epoch=best_epoch, history=history))


@torch.inference_mode()
def mist_predictions(meta, *, rank_formulas=False):
    source = sources()["test"]
    model, threshold = load_model()
    model.eval()
    predictions = []
    formulas = []
    for start in range(0, len(meta), 16):
        indices = [row["position"] for row in meta[start:start + 16]]
        batch = source.batch(indices, "cuda")
        width = batch["inputs"][0].shape[1]
        hints = torch.zeros((len(indices), width, 2, HINT_SIZE), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values, scores, _, _ = model((*batch["inputs"], hints), batch["counts"], batch["features"])
        predictions.append((values > threshold).cpu().numpy())
        if rank_formulas:
            mask = batch["mask"]
            order = rank_scores(scores, mask).argsort(dim=1, descending=True, stable=True)
            for counts, ranks, valid in zip(source.data["counts"][indices], order.cpu().numpy(),
                                           mask.cpu().numpy(), strict=True):
                hypotheses = []
                for index in ranks[valid[ranks]]:
                    formula = format_formula(dict(zip(ELEMENTS, map(int, counts[index]), strict=True)))
                    if supports_formula(formula):
                        hypotheses.append(formula)
                    if len(hypotheses) == FORMULA_COUNT:
                        break
                formulas.append(hypotheses)
    return np.concatenate(predictions), formulas


def evaluate(output, report_dir, checkpoint, device, include_mist, formula_source, buddy_results=None):
    meta = json.loads((output / "cohort.json").read_text())["test"]
    assert len({row["key"] for row in meta}) == len(meta)
    buddy_fallbacks = 0
    if formula_source == "buddy":
        results = json.loads(buddy_results.read_text())
        by_source = {item["source_row"]: item for item in results}
        if len(by_source) != len(results) or set(by_source) != {row["source_row"] for row in meta}:
            raise ValueError("BUDDY results must contain exactly one record per saved test spectrum.")
        for row in meta:
            result = by_source[row["source_row"]]
            formulas = [formula for formula in result["formulas"] if supports_formula(formula)]
            if formulas and result.get("effective_adduct") == result.get("adduct"):
                row["formulas"] = formulas[:FORMULA_COUNT]
            else:
                buddy_fallbacks += 1
    data, ids = load_pairs(output / "test.npz", device)
    raw = data["raw"].bool()
    edited, fp_metrics = raw, None
    if len(ids):
        editor = Editor().to(device)
        saved = torch.load(output / "editor.pt", map_location=device, weights_only=True)
        editor.load_state_dict(saved["model"])
        edited = edit(raw, probabilities(editor, data), saved["thresholds"])
        target = data["target"].bool()
        _, top = np.unique(ids, return_index=True)
        fp_metrics = dict(raw_pair_tanimoto=float(tanimoto(raw, target).mean()),
                          edited_pair_tanimoto=float(tanimoto(edited, target).mean()),
                          raw_top_neighbor_tanimoto=float(tanimoto(raw[top], target[top]).mean()),
                          edited_top_neighbor_tanimoto=float(tanimoto(edited[top], target[top]).mean()),
                          mean_added_bits=float((edited & ~raw).sum(1).float().mean()),
                          mean_removed_bits=float((raw & ~edited).sum(1).float().mean()),
                          thresholds=saved["thresholds"])
        del editor, target, saved
    print(f"Test fingerprints {fp_metrics}", flush=True)
    fingerprints = dict(raw=raw.cpu().numpy(), edited=edited.cpu().numpy())
    del data, raw, edited
    if include_mist or formula_source == "mist":
        baseline, ranked = mist_predictions(meta, rank_formulas=formula_source == "mist")
        if include_mist:
            fingerprints["mist"] = baseline
        if ranked:
            for row, formulas in zip(meta, ranked, strict=True):
                row["formulas"] = formulas or row["formulas"]
    torch.cuda.empty_cache()
    decoder = MSGPTDecoder(device, checkpoint)
    decoder.enable_cached_generation("eager", cuda_graph=device == "cuda", graph_batch_size=8, prefix_attention=True)
    prompts = []
    for i, row in enumerate(meta):
        formulas = [formula for formula in row["formulas"] if supports_formula(formula)]
        neighbors = np.flatnonzero(ids == i)
        row["formulas"] = formulas
        if not formulas:
            continue
        for slot in range(FORMULA_COUNT):
            formula = formulas[slot % len(formulas)]
            for j in range(NEIGHBORS):
                pair = int(neighbors[(j + slot * NEIGHBORS) % len(neighbors)]) if len(neighbors) else None
                prompts.append((i, formula, pair))
    # Keep the covered queries in the same decode batches in all three arms.
    prompts.sort(key=lambda prompt: prompt[2] is None)
    arm_order = tuple(sorted(fingerprints, key=lambda name: name != "mist")) if formula_source == "buddy" else tuple(fingerprints)
    for name in arm_order:
        bits = fingerprints[name]
        results = decode_arm(decoder, name, bits, prompts, meta)
        for row, result in zip(meta, results, strict=True):
            row[name] = result
        hits = [result["rank"] for result in results if result["rank"] and result["rank"] <= RANK_LIMIT]
        print(f"{name}: MRR@25 {sum(1 / rank for rank in hits) / len(meta):.6f}, "
              f"exact hits {len(hits)}/{len(meta)}", flush=True)
    report = summarize(meta, tuple(fingerprints))
    report.update(fingerprints=fp_metrics, checkpoint=str(checkpoint), seed=SEED, formula_source=formula_source,
                  draws_per_eligible_molecule=FORMULA_COUNT * NEIGHBORS * DRAWS_PER_PROMPT,
                  strong_analog=dict(min_alignment=STRONG_SCORE, min_matched_peaks=STRONG_MATCHES),
                  data=json.loads((output / "data.json").read_text()),
                  training=json.loads((output / "training.json").read_text()))
    if formula_source == "buddy":
        report.update(buddy_results=str(buddy_results), standalone_formula_fallbacks=buddy_fallbacks)
    cohort = json.loads((output / "cohort.json").read_text())
    report["cohort"] = {
        name: dict(spectra=len(rows), with_analog=sum(bool(row["neighbors"]) for row in rows),
                   same_formula_isomer_pairs=sum(ref["formula"] == row["truth_formula"]
                                                  for row in rows for ref in row["neighbors"]))
        for name, rows in cohort.items()
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "summary.json", report)
    write_json(report_dir / "molecules.json", meta)
    print(json.dumps(report["groups"], indent=2), flush=True)


def decode_arm(decoder, name, bits, prompts, meta, *, query_fingerprints=False):
    tallies = [Counter() for _ in meta]
    candidates = [{} for _ in meta]
    draws = Counter()
    query_fingerprints = query_fingerprints or name == "mist"
    active = [prompt for prompt in prompts if query_fingerprints or prompt[2] is not None]
    with rdBase.BlockLogs():
        for start in range(0, len(active), 8):
            batch = active[start:start + 8]
            torch.manual_seed(SEED + start)
            indices = [query if query_fingerprints else pair for query, _, pair in batch]
            generated = decoder.generate_batch(bits[indices], [formula for _, formula, _ in batch], DRAWS_PER_PROMPT)
            for (query, formula, _), results in zip(batch, generated, strict=True):
                draws[query] += DRAWS_PER_PROMPT
                for candidate in results:
                    if candidate["formula"] != formula:
                        continue
                    key = connectivity_key(candidate["smiles"])
                    if key:
                        tallies[query][key] += candidate["count"]
                        candidates[query][key] = candidate["smiles"]
            if (start + 8) % 256 == 0 or start + 8 >= len(active):
                print(f"{name} decoded {min(start + 8, len(active)):,}/{len(active):,} prompts", flush=True)
    results = []
    for i, (row, counts) in enumerate(zip(meta, tallies, strict=True)):
        ordered = sorted(counts, key=lambda key: (-counts[key], key))
        rank = ordered.index(row["key"]) + 1 if row["key"] in counts else None
        results.append(dict(rank=rank, draws=draws[i], candidates=len(ordered),
                            top_25=[candidates[i][key] for key in ordered[:RANK_LIMIT]]))
    return results


def summarize(meta, arms):
    groups = dict(all=[], strong=[], weak=[], no_analog=[], weak_with_analog=[], with_analog=[])
    for row in meta:
        neighbors = row["neighbors"]
        strong = any(ref["score"] >= STRONG_SCORE and ref["matches"] >= STRONG_MATCHES for ref in neighbors)
        groups["all"].append(row)
        groups["strong" if strong else "weak"].append(row)
        if neighbors:
            groups["with_analog"].append(row)
            if not strong:
                groups["weak_with_analog"].append(row)
        else:
            groups["no_analog"].append(row)
        assert row["raw"]["draws"] == row["edited"]["draws"]
        assert not any(ref["key"] == row["key"] for ref in neighbors)
    results = {}
    for name, rows in groups.items():
        result = dict(molecules=len(rows), true_formula_in_top_3=sum(row["truth_formula"] in row["formulas"] for row in rows))
        rr = {}
        for arm in arms:
            ranks = [row[arm]["rank"] for row in rows]
            rr[arm] = np.array([1 / rank if rank and rank <= RANK_LIMIT else 0.0 for rank in ranks])
            result[arm] = dict(mrr_at_25=float(rr[arm].mean()) if rows else None,
                               exact_at_25=int(np.count_nonzero(rr[arm])), exact_generated=sum(rank is not None for rank in ranks),
                               exact_at_1=ranks.count(1), draws=sum(row[arm]["draws"] for row in rows),
                               with_candidates=sum(bool(row[arm]["candidates"]) for row in rows))
        if rows:
            paired = rr["edited"] - rr["raw"]
            rng = np.random.default_rng(SEED)
            bounds = np.quantile(rng.choice(paired, (10000, len(paired))).mean(1), (0.025, 0.975))
            result["edited_minus_raw"] = dict(mrr_at_25=float(paired.mean()), bootstrap_95=bounds.tolist(),
                                               wins=int((paired > 0).sum()), losses=int((paired < 0).sum()))
        results[name] = result
    return dict(groups=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analog_fp_smoke")
    parser.add_argument("--report", type=Path, default=Path("experiments/results/analog_fp_smoke"))
    parser.add_argument("--library", type=Path, default=ROOT / "gnps-library.json")
    parser.add_argument("--decoder", type=Path, default=STUDENT)
    parser.add_argument("--train-size", type=int, default=8000)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--train-minutes", type=float, default=20)
    parser.add_argument("--recover-pairs", action="store_true", help="Reuse pair arrays from an interrupted preparation.")
    parser.add_argument("--no-mist", action="store_true")
    parser.add_argument("--formula-source", choices=("standalone", "mist", "buddy"), default="standalone")
    parser.add_argument("--buddy-results", type=Path,
                        default=Path("experiments/results/buddy_formula_smoke/molecules.json"))
    args = parser.parse_args()
    if not 1 <= args.train_size <= 10000 or not 1 <= args.test_size <= 2500 or args.train_minutes <= 0:
        parser.error("Use 1–10,000 training spectra, 1–2,500 test molecules and a positive training budget.")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and (not args.no_mist or args.formula_source == "mist"):
        parser.error("Use --no-mist and a formula source other than MIST for a CPU run.")
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output / "experiment.lock"):
        if not (args.output / "data.json").exists():
            prepare(args.library, args.output, args.train_size, args.test_size, recover_pairs=args.recover_pairs)
        else:
            data = json.loads((args.output / "data.json").read_text())
            cohort = json.loads((args.output / "cohort.json").read_text())
            if (Path(data["library"]).resolve() != args.library.resolve()
                    or len(cohort["test"]) != args.test_size
                    or data.get("train_size", len(cohort["train"])) != args.train_size):
                parser.error("Cached data uses a different cohort or library. Choose a new --output directory.")
        if not (args.output / "training.json").exists():
            train(args.output, args.train_minutes, device)
        evaluate(args.output, args.report, args.decoder, device, not args.no_mist, args.formula_source, args.buddy_results)


if __name__ == "__main__":
    main()

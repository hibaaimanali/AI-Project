"""Train MIST to complete sparse fingerprints supplied before spectral attention."""

import argparse
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from SMILES_decoder_module.fingerprint import FP_BITS
from SMILES_decoder_module.generate import MSGPTDecoder
from .analog_fingerprint import FORMULA_COUNT, NEIGHBORS, SEED, decode_arm
from .casmi_library_benchmark import ARTIFACTS
from .finetune_data import write_json
from .finetune_mist import atomic_save
from .library_bit_locks import MODELS, decode_summary
from .library_mist_train import HintData, REFERENCE
from .msgpt_input_audit import bit_counts
from .peak_group_data import sources
from .peak_group_mist import load_model
from .wide_native_lock import run_lock


HINT_LIMIT = 8
HINT_BINS = (0.15, 0.30, 0.50, 0.70)
LOWER_CUTOFFS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
CACHE = ARTIFACTS / "library_mist_5h_dec08"


class FingerprintCompletion(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        width = backbone.cls.shape[-1]
        self.adapter = nn.Sequential(nn.Linear(FP_BITS, 128, bias=False), nn.GELU(),
                                     nn.Linear(128, width, bias=False))
        nn.init.zeros_(self.adapter[-1].weight)

    def forward(self, spectra, partial=None):
        context = None if partial is None else self.adapter(partial)
        probability, _ = self.backbone(spectra, fingerprint_context=context)
        return probability.float()


def sparse_library_hints(strength, reliability=None):
    values, indices = strength.topk(HINT_LIMIT, dim=1)
    weights = values if reliability is None else reliability[torch.bucketize(values, values.new_tensor(HINT_BINS))]
    return torch.zeros_like(strength).scatter_(1, indices, weights.masked_fill(values <= 0, 0))


def training_oracle(target, rng, *, clean=False):
    """Sample true hints and occasional false hints to teach tolerance to library mistakes."""
    # Randomly select positives without replacement, with fewer when a molecule is small.
    shuffled = torch.rand(target.shape, device=target.device, generator=rng)
    positive = (shuffled + 2 * target).topk(HINT_LIMIT, dim=1).indices
    n = torch.full((len(target), 1), HINT_LIMIT, device=target.device)
    if not clean:
        n = torch.randint(2, HINT_LIMIT + 1, n.shape, device=target.device, generator=rng)
    active = (torch.arange(HINT_LIMIT, device=target.device) < n) & target.gather(1, positive).bool()
    if clean:
        return torch.zeros_like(target).scatter_(1, positive, active.float() * 0.95)
    negative = (shuffled + 2 * (1 - target)).topk(HINT_LIMIT, dim=1).indices
    corrupted = (torch.rand(active.shape, device=target.device, generator=rng) < 0.12) & active
    partial = torch.zeros_like(target).scatter_(1, positive, (active & ~corrupted).float() * 0.90)
    return partial.scatter_(1, negative, corrupted.float() * 0.75)


def fit_reliability(data, indices):
    """Estimate precision of measured fragment hints using the training split only."""
    counts = np.zeros(len(HINT_BINS) + 1, dtype=np.int64)
    hits = np.zeros_like(counts)
    for start in range(0, len(indices), 128):
        rows = indices[start:start + 128]
        evidence = data.hints[rows]
        target = np.unpackbits(data.source.data["spectra"][data.indices[rows]]["target"], axis=1)
        present = evidence > 0
        bins = np.searchsorted(HINT_BINS, evidence[present], side="left")
        counts += np.bincount(bins, minlength=len(counts))
        hits += np.bincount(bins[target[present].astype(bool)], minlength=len(counts))
    overall = (hits.sum() + 1) / (counts.sum() + 2)
    reliability = ((hits + 20 * overall) / (counts + 20)).astype(np.float32)
    return torch.as_tensor(reliability, device="cuda"), [
        dict(hints=int(n), correct=int(k), estimated_precision=float(p))
        for n, k, p in zip(counts, hits, reliability, strict=True)]


def completion_loss(probability, target, partial):
    p = probability.clamp(1e-6, 1 - 1e-6)
    tp = (p * target).sum(1)
    fp = (p * (1 - target)).sum(1)
    fn = ((1 - p) * target).sum(1)
    overlap = 1 - ((tp + 1e-6) / (tp + 0.35 * fp + 0.65 * fn + 1e-6)).mean()
    # The completion objective emphasizes true bits outside the supplied partial.
    unseen_positive = (partial == 0) & target.bool()
    missing = -(p.log() * unseen_positive).sum() / unseen_positive.sum().clamp_min(1)
    return overlap + 0.12 * missing


@torch.inference_mode()
def predict(model, data, reliability, *, controls=False):
    outputs = {}
    supplied = {}
    targets = []
    rng = torch.Generator(device="cuda").manual_seed(SEED + 8)
    for start in range(0, len(data), 32):
        inputs, support, target = data.batch(np.arange(start, min(len(data), start + 32)))
        real = sparse_library_hints(support, reliability)
        partials = {"library_conditioned": real}
        if controls:
            partials["high_confidence_only"] = real.masked_fill(real < 0.80, 0)
            partials["oracle_conditioned"] = training_oracle(target, rng, clean=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base = model(inputs)
            empty = model(inputs, torch.zeros_like(real)) if start == 0 else None
            if empty is not None:
                torch.testing.assert_close(empty, base, rtol=0, atol=0)
            predictions = {"mist": base}
            for name, partial in partials.items():
                conditioned = model(inputs, partial)
                # No evidence retains the exact pretrained MIST output.
                conditioned = torch.where(partial.any(1, keepdim=True), conditioned, base)
                predictions[name] = conditioned
                supplied.setdefault(name, []).append(partial.bool().cpu().numpy())
        for name, prediction in predictions.items():
            outputs.setdefault(name, []).append(prediction.cpu().numpy())
        targets.append(target.bool().cpu().numpy())
    probabilities = {name: np.concatenate(values) for name, values in outputs.items()}
    masks = {name: np.concatenate(values) for name, values in supplied.items()}
    return probabilities, masks, np.concatenate(targets)


def bit_changes(base, changed, target):
    added, removed = changed & ~base, base & ~changed
    return dict(molecules_changed=int((base != changed).any(1).sum()),
                added_correct=int((added & target).sum()), added_wrong=int((added & ~target).sum()),
                removed_correct=int((removed & target).sum()), removed_wrong=int((removed & ~target).sum()))


def evaluate(prediction, threshold):
    probabilities, masks, target = prediction
    bits = {name: values > threshold for name, values in probabilities.items()}
    if "oracle_conditioned" in masks:
        bits["oracle_copy_only"] = bits["mist"] | masks["oracle_conditioned"]
    metrics = {name: bit_counts(values, target) for name, values in bits.items()}
    for name, mask in masks.items():
        covered = mask.any(1)
        metrics[name].update(supplied_bits=int(mask.sum()), correct_supplied_bits=int((mask & target).sum()),
                             molecules_with_partial=int(covered.sum()),
                             changes_from_mist=bit_changes(bits["mist"], bits[name], target))
        if covered.any():
            truth = target[covered] & ~mask[covered]
            metrics[name]["unsupplied_bits"] = bit_counts(bits[name][covered] & ~mask[covered], truth)
            metrics[name]["mist_unsupplied_bits"] = bit_counts(bits["mist"][covered] & ~mask[covered], truth)
    return bits, metrics


def cutoff_sweep(prediction, original):
    probabilities, _, target = prediction
    curve = []
    for cutoff in sorted({original, *LOWER_CUTOFFS}):
        base = probabilities["mist"] > cutoff
        completed = probabilities["library_conditioned"] > cutoff
        before, after = bit_counts(base, target), bit_counts(completed, target)
        curve.append(dict(cutoff=cutoff, mist_tanimoto=before["tanimoto"], conditioned_tanimoto=after["tanimoto"],
                          mist_active=before["mean_predicted_active"], conditioned_active=after["mean_predicted_active"],
                          **bit_changes(base, completed, target)))
    return curve


def run(args):
    started = monotonic()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cuda_rng = torch.Generator(device="cuda").manual_seed(SEED)

    def status(stage, **fields):
        print(stage, fields, flush=True)
        write_json(args.output / "status.json", dict(stage=stage, pid=os.getpid(), **fields))

    status("loading")
    data = sources()
    paths = [args.cache / "pilot.npz"]
    if not args.smoke:
        paths += [args.cache / "train.npz", *sorted(args.cache.glob("extra_*.npz"))]
    train = HintData(data["train"], paths)
    validation = HintData(data["validation"], [args.cache / "validation.npz"])
    test = HintData(data["test"], [args.cache / "test.npz"])
    if args.smoke:
        validation = validation.subset(rng.choice(len(validation), 64, replace=False))
        test = test.subset(np.arange(12))
    rows = json.loads(REFERENCE.read_text())[:len(test)]
    if not np.array_equal(test.source.data["source_rows"][test.indices], [row["source_row"] for row in rows]):
        raise ValueError("Test library hints and saved formula prompts refer to different spectra")
    group, threshold = load_model()
    model = FingerprintCompletion(group.base.backbone).cuda()
    del group
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=8e-4, weight_decay=0.01, fused=True)
    reliability, calibration = fit_reliability(train, rng.choice(len(train), min(8192, len(train)), replace=False))
    _, initial = evaluate(predict(model, validation, reliability), threshold)
    baseline_tanimoto = initial["mist"]["tanimoto"]
    best = -math.inf
    best_step = 0
    checkpoint = args.output / "selected.pt"
    status("training", readings=len(train), validation=len(validation), initial_tanimoto=baseline_tanimoto)
    step, limit = 0, 256 if args.smoke else math.inf
    deadline = started + args.minutes * 60 - (0 if args.smoke else 12 * 60)
    interval = 64 if args.smoke else 300
    while step < limit and monotonic() < deadline:
        positions = rng.choice(len(train), 32, replace=False)
        inputs, support, target = train.batch(positions)
        synthetic = training_oracle(target, cuda_rng)
        real = sparse_library_hints(support, reliability)
        use_real = torch.rand((len(target), 1), device="cuda", generator=cuda_rng) < 0.40
        partial = torch.where(use_real, real, synthetic)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probability = model(inputs, partial)
        loss = completion_loss(probability, target, partial)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step % interval == 0 or step == limit:
            predicted = predict(model, validation, reliability, controls=True)
            curve = cutoff_sweep(predicted, threshold)
            best_cut = max(curve, key=lambda row: row["conditioned_tanimoto"])
            _, metrics = evaluate(predicted, best_cut["cutoff"])
            library = best_cut["conditioned_tanimoto"]
            unhinted = metrics["oracle_conditioned"]["unsupplied_bits"]["tanimoto"]
            score = 0.5 * (library + unhinted)
            if score > best:
                best, best_step = score, step
                atomic_save(dict(adapter=model.adapter.state_dict(), step=step), checkpoint)
            status("training", step=step, loss=float(loss.detach()), library_tanimoto=library,
                   oracle_unsupplied_tanimoto=unhinted, validation_score=score,
                   best_validation_score=best, best_step=best_step, cutoff=best_cut["cutoff"],
                   molecules_changed=best_cut["molecules_changed"])

    if not step:
        raise RuntimeError("Completion pilot did not execute a training update")
    atomic_save(dict(adapter=model.adapter.state_dict(), step=step), args.output / "final.pt")
    report = dict(train_readings=len(train), validation_readings=len(validation), test_readings=len(test),
                  trained_steps=step, selected_step=best_step, threshold=threshold, hint_bins=HINT_BINS,
                  validation_baseline_tanimoto=baseline_tanimoto,
                  training_hint_reliability=calibration, decoder={})
    selected = checkpoint if best_step else args.output / "final.pt"
    payload = torch.load(selected, map_location="cuda", weights_only=True)
    model.adapter.load_state_dict(payload["adapter"])
    report["evaluated_step"] = payload["step"]
    status("evaluating", step=payload["step"])
    valid_predictions = predict(model, validation, reliability, controls=True)
    report["validation_cutoff_sweep"] = cutoff_sweep(valid_predictions, threshold)
    # Publish the best validation cutoff and a lower, active cutoff as a matched sensitivity check.
    best_cut = max(report["validation_cutoff_sweep"], key=lambda row: row["conditioned_tanimoto"])["cutoff"]
    lower_active = [row for row in report["validation_cutoff_sweep"]
                    if row["cutoff"] < threshold and row["molecules_changed"] > 0]
    sensitivity_cut = max(lower_active, key=lambda row: row["conditioned_tanimoto"])["cutoff"] if lower_active else 0.40
    report.update(validation_best_cutoff=best_cut, matched_lower_cutoff=sensitivity_cut)
    held = predict(model, test, reliability, controls=True)
    report["test_cutoff_sweep"] = cutoff_sweep(held, threshold)
    bits, report["fingerprints"] = evaluate(held, sensitivity_cut)
    variants = {"mist_original_cutoff": held[0]["mist"] > threshold,
                "mist": bits["mist"], "library_conditioned": bits["library_conditioned"],
                "high_confidence_only": bits["high_confidence_only"],
                "oracle_copy_only": bits["oracle_copy_only"], "oracle_conditioned": bits["oracle_conditioned"]}
    write_json(args.output / "summary.json", report)
    del model, optimizer, payload
    torch.cuda.empty_cache()

    prompts = [(i, formulas[slot % len(formulas)], i)
               for i, row in enumerate(rows) if (formulas := row["formulas"])
               for slot in range(FORMULA_COUNT) for _ in range(NEIGHBORS)]
    decoder = MSGPTDecoder("cuda", args.decoder)
    decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=8, prefix_attention=True)
    decoded = {}
    bootstrap = np.random.default_rng(SEED).integers(0, len(rows), (4000, len(rows)))
    for name, fingerprint in variants.items():
        status("decoding", arm=name, prompts=len(prompts))
        identical = next((arm for arm in decoded if np.array_equal(variants[arm], fingerprint)), None)
        predictions = decoded[identical] if identical else decode_arm(
            decoder, f"completion_{name}", fingerprint, prompts, rows)
        decoded[name] = predictions
        metrics, rr = decode_summary(predictions)
        if name == "mist_original_cutoff":
            baseline = rr
        delta = rr - baseline
        metrics.update(mrr_delta=float(delta.mean()), paired_ci_95=np.quantile(
            delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(), identical_to=identical)
        if "mist" in report["decoder"] and name != "mist":
            _, matched = decode_summary(decoded["mist"])
            metrics["mrr_delta_at_matched_cutoff"] = float((rr - matched).mean())
        report["decoder"][name] = metrics
        write_json(args.output / f"{name}_molecules.json", [
            dict(source_row=row["source_row"], key=row["key"], **prediction)
            for row, prediction in zip(rows, predictions, strict=True)])
        write_json(args.output / "summary.json", report)
    report["elapsed_seconds"] = monotonic() - started
    write_json(args.output / "summary.json", report)
    status("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--decoder", type=Path, default=MODELS / "msgpt_reduce_33.pt")
    parser.add_argument("--minutes", type=float, default=180)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.minutes <= (0 if args.smoke else 12):
        parser.error("Use a positive budget with 12 extra minutes for full-run decoding")
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output / "experiment.lock"):
        try:
            run(args)
        except Exception as error:
            write_json(args.output / "status.json", dict(stage="failed", pid=os.getpid(), error=str(error)))
            raise


if __name__ == "__main__":
    main()

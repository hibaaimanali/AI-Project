"""Freeze native MIST selection, score the preserved holdout, and export fingerprints."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from .distill_expand import cached_mist, mist_adducts
from .encoder_test import _mist_records, _pair_summary, _report, _tanimoto
from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import SEED, init_worker, write_json
from .finetune_mist import atomic_save, tensor_batch
from .mist_encoder import MistEncoder
from .native_mist import NATIVE_ARCHITECTURE, NativeSpectrumEncoder, native_batch
from .native_mist_eligibility import capture_eligible_pair, epoch_requirement
from .native_mist_training import ARMS, PairedTrainingData
from .peak_bag_aux import load_peak_bag, tensor_batch as binned_batch
from .raw_inference import predict
from .raw_spectra import open_cache, prepare_cache, raw_adducts


BOOTSTRAP_RESAMPLES = 10_000


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _blank_native(cache, indices, device):
    (mz, intensity, padding), target = native_batch(cache, indices, device)
    return (mz.zero_(), intensity.zero_(), padding.fill_(True)), target


def _blank_binned(cache, indices, device):
    return binned_batch(cache, indices, device, blank_peaks=True)


def _heldout_metrics(probability, target, names, rejected, threshold, total):
    report = _report(probability, target, names, threshold, total)
    for name, subset in (("mist_rejected", rejected), ("mist_supported", ~rejected)):
        report[name] = fingerprint_report(probability[subset], target[subset], names[subset], threshold=threshold)
    return report


def _paired_interval(first, second):
    summary = _pair_summary(first, second)
    if not len(first):
        return summary
    differences = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    means = np.empty(BOOTSTRAP_RESAMPLES)
    for start in range(0, len(means), 128):
        stop = min(start + 128, len(means))
        indices = rng.integers(0, len(differences), size=(stop - start, len(differences)))
        means[start:stop] = differences[indices].mean(axis=1)
    low, high = np.percentile(means, (2.5, 97.5))
    summary["delta_tanimoto_ci95"] = [float(low), float(high)]
    return summary


def verify_compact_student(args, device):
    report = _read(args.output / "distill_report.json")
    checkpoint = args.output / "student.ckpt"
    model = MistEncoder(checkpoint, device).materialize_for_inference()
    cache = cached_mist(args.prior, "validation")
    probability, target = collect_predictions(model.model, cache, 64, device, tensor_batch)
    threshold = report["selected"]["validation"]["threshold"]
    result = fingerprint_report(probability, target, mist_adducts(cache), threshold=threshold)
    result.update(teacher_tanimoto=report["teacher_validation_tanimoto"],
                  teacher_minus_student=report["teacher_validation_tanimoto"] - result["tanimoto"],
                  stored_learned_scalars=model.parameter_count, checkpoint_bytes=checkpoint.stat().st_size)
    if result["teacher_minus_student"] > 0.01 or model.parameter_count > 29_254_299:
        raise RuntimeError("Second packed student failed its margin or learned scalar target on CUDA")
    write_json(args.output / "student_gpu_validation.json", result)


def evaluate(args, device):
    out = args.output
    baseline = out / "binned_baseline" / "peak_bag.ckpt"
    baseline_status = _read(out / "binned_baseline" / "status.json")
    if not baseline_status["settings"].get("spectrum_only"):
        raise RuntimeError("Expected a binned comparator trained without precursor, formula, or adduct metadata")
    payload = torch.load(baseline, map_location="cpu", weights_only=True, mmap=True)
    baseline_threshold = payload["validation"]["validation"]["threshold"]
    training = _read(out / "native_training_report.json")
    trained_steps = training["optimizer_steps_per_arm"]
    settings = training["settings"]
    rule = epoch_requirement(training["total_train_readings"], settings["batch_size"] - settings["paired_per_batch"])
    first_eligible_step = rule["first_eligible_update_per_arm"]
    if trained_steps < first_eligible_step:
        raise RuntimeError(f"Three primary epochs need {first_eligible_step:,} updates per arm; completed {trained_steps:,}")
    selection_path = out / "final_checkpoint.json"
    if selection_path.exists():
        selection = _read(selection_path)
        if selection["step_per_arm"] < first_eligible_step or selection.get("epoch_requirement") != rule:
            raise RuntimeError("The recorded frozen selection predates the three-epoch requirement")
    else:
        if not (out / "student_gpu_validation.json").exists():
            verify_compact_student(args, device)
        snapshot_path = out / "native_final_eligible_pair.pt"
        selected = capture_eligible_pair(out, rule, destination=snapshot_path.name)
        if selected is None or not first_eligible_step <= selected["step"] <= trained_steps:
            raise RuntimeError("No matched validation checkpoint has three full primary epochs")
        snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=True, mmap=True)
        for name, width in ARMS.items():
            arm_selection = {"step": selected["step"], "validation": selected["arm_validation"][name],
                             "epoch_requirement": rule}
            atomic_save({"architecture": NATIVE_ARCHITECTURE, "backbone_config": snapshot["configuration"],
                         "residual_width": width, "model": snapshot["states"][name], "selection": arm_selection},
                        out / f"eligible_{name}.ckpt")
        del snapshot
        winner = max(ARMS, key=lambda name: selected["arm_validation"][name]["tanimoto"])
        data = PairedTrainingData(args.raw_cache, out, warm=False)
        model = load_peak_bag(payload, device)
        probability, target = collect_predictions(model, data.validation, 128, device, binned_batch, autocast=False)
        baseline_val = _heldout_metrics(probability, target, data.adducts, data.mist_rejected, baseline_threshold,
                                       len(data.validation))
        del model
        checkpoint = out / "final_encoder.ckpt"
        temporary = checkpoint.with_suffix(".tmp")
        copyfile(out / f"eligible_{winner}.ckpt", temporary)
        temporary.replace(checkpoint)
        selection = {"selected_arm": winner, "checkpoint": str(checkpoint.resolve()), "step_per_arm": selected["step"],
                     "validation": selected["arm_validation"], "compared_spectrum_only_binned_validation": baseline_val,
                     "rule": "Maximize paired mean validation Tanimoto after three complete primary epochs, then choose the higher arm.",
                     "epoch_requirement": rule, "updates_completed_per_arm": trained_steps,
                     "full_primary_epochs_at_selection": selected["step"] * rule["primary_readings_per_update"] // rule["eligible_training_readings"],
                     "inputs": ["fragment m/z", "fragment relative intensity"],
                     "checkpoint_bytes": {name: (out / f"eligible_{name}.ckpt").stat().st_size for name in ARMS},
                     "binned_checkpoint_bytes": baseline.stat().st_size}
        write_json(selection_path, selection)
        print(f"Frozen selection | {winner} | common step {selected['step']:,}", flush=True)

    report_path = out / "test_report.json"
    if not report_path.exists():
        init_worker()
        vocabulary = _read(args.raw_cache / "raw_vocabulary.json")
        coverage = prepare_cache(args.data, args.raw_cache, "test", vocabulary, args.workers)
        raw, _ = open_cache(args.raw_cache, "test")
        indices = np.load(args.raw_cache / "splits" / "test_rows.npy", allow_pickle=False)
        _, mist_positions, total = _mist_records(args.prior / "test.parquet")
        if len(indices) != total:
            raise RuntimeError("The raw cache and preserved heldout parquet disagree")
        raw_positions = np.searchsorted(indices, raw["source_row"])
        if np.any(raw_positions >= total) or not np.array_equal(indices[raw_positions], raw["source_row"]):
            raise RuntimeError("Raw holdout readings do not align with the preserved test split")
        rejected_all = np.ones(total, dtype=bool)
        rejected_all[mist_positions] = False
        rejected = rejected_all[raw_positions]
        adducts = raw_adducts(raw)
        reports, scores = {}, {}

        def score(name, model, features, threshold, *, autocast=True):
            probability, target = collect_predictions(model, raw, 64, device, features, autocast=autocast)
            reports[name] = _heldout_metrics(probability, target, adducts, rejected, threshold, total)
            scores[name] = np.zeros(total, dtype=np.float64)
            scores[name][raw_positions] = _tanimoto(probability >= threshold, target)
            for group, subset in (("mist_rejected", rejected_all), ("mist_supported", ~rejected_all)):
                group_total = int(subset.sum())
                group_scored = int(subset[raw_positions].sum())
                reports[name][group].update(total_holdout_readings=group_total, scored_readings=group_scored,
                                            coverage=group_scored / group_total if group_total else None,
                                            all_reading_tanimoto=float(scores[name][subset].mean()) if group_total else None)
            print(f"Heldout {name} | {reports[name]['all_reading_tanimoto']:.6f} Tanimoto on {len(raw):,} readings", flush=True)

        for name in ARMS:
            saved = torch.load(out / f"eligible_{name}.ckpt", map_location="cpu", weights_only=True, mmap=True)
            if saved["selection"]["step"] != selection["step_per_arm"]:
                raise RuntimeError(f"The {name} checkpoint does not match the frozen eligible step")
            encoder = NativeSpectrumEncoder(saved, device)
            score(name, encoder.model, native_batch, encoder.threshold)
            score(f"{name}_blank_peaks", encoder.model, _blank_native, encoder.threshold)
            del encoder, saved
        model = load_peak_bag(payload, device)
        score("binned_baseline", model, binned_batch, baseline_threshold, autocast=False)
        score("binned_baseline_blank_peaks", model, _blank_binned, baseline_threshold, autocast=False)
        del model
        pairs = {"residual_vs_control_all": _paired_interval(scores["residual"], scores["control"]),
                 "residual_vs_control_rejected": _paired_interval(scores["residual"][rejected_all], scores["control"][rejected_all]),
                 "residual_vs_control_supported": _paired_interval(scores["residual"][~rejected_all], scores["control"][~rejected_all])}
        for arm in (*ARMS, "binned_baseline"):
            pairs[f"{arm}_vs_blank"] = _paired_interval(scores[arm], scores[f"{arm}_blank_peaks"])
        for arm in ARMS:
            pairs[f"{arm}_vs_binned"] = _paired_interval(scores[arm], scores["binned_baseline"])
            pairs[f"{arm}_vs_binned_rejected"] = _paired_interval(scores[arm][rejected_all], scores["binned_baseline"][rejected_all])
            pairs[f"{arm}_vs_binned_supported"] = _paired_interval(scores[arm][~rejected_all], scores["binned_baseline"][~rejected_all])
        result = {"selected_arm": selection["selected_arm"], "selection_step_per_arm": selection["step_per_arm"],
                  "epoch_requirement": rule, "updates_completed_per_arm": trained_steps,
                  "full_primary_epochs_at_selection": selection["full_primary_epochs_at_selection"],
                  "heldout_readings": total, "readings_rejected_by_mist": int(rejected_all.sum()), "raw_coverage": coverage,
                  "holdout_interpretation": ("Preserved CASMI labeled holdout with one reading per reserved molecule. "
                                             "This set was scored in an earlier experiment. It was excluded from the current "
                                             "training, validation and model selection. Independent external replication remains unmeasured."),
                  "paired_interval_method": {"method": "paired percentile bootstrap of mean Tanimoto differences",
                                             "unit": "one reading per heldout molecule", "confidence": 0.95,
                                             "resamples": BOOTSTRAP_RESAMPLES, "seed": SEED,
                                             "conditioning": "Fixed selected checkpoints and thresholds",
                                             "unscored_readings": "Tanimoto zero"},
                  "formula_masked": "All predictors receive only fragment m/z and relative intensity.",
                  "test_metrics": reports, "paired_comparisons": pairs}
        write_json(report_path, result)

    predictions = out / "competition_fingerprints.npz"
    if not predictions.exists():
        predict(args.unlabeled_data, Path(selection["checkpoint"]), predictions, device)
    status = {"stage": "complete", "selected_arm": selection["selected_arm"],
              "checkpoint": selection["checkpoint"], "report": str(report_path.resolve()),
              "unlabeled_predictions": str(predictions.resolve())}
    write_json(out / "native_result.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--unlabeled-data", required=True, type=Path)
    parser.add_argument("--raw-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    evaluate(args, torch.device("cuda"))


if __name__ == "__main__":
    main()

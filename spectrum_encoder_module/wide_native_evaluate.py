"""Compare the selected wider native MIST to its previous winner on the frozen holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .encoder_test import _mist_records, _tanimoto
from .encoder_validation import collect_predictions
from .expanded_encoder import load_spectrum_encoder
from .finetune_data import init_worker, write_json
from .native_mist import native_batch
from .native_mist_evaluate import _blank_native, _heldout_metrics, _paired_interval
from .raw_inference import predict
from .raw_spectra import open_cache, prepare_cache, raw_adducts
from .wide_native_lock import run_lock


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(args, device):
    output = args.output
    trained = _load(output / "training_report.json")
    checkpoint = output / "selected.ckpt"
    final_path = output / "final_checkpoint.json"
    selected = trained["selected"]
    rule = trained["settings"]["epoch_requirement"]
    if selected["step"] < rule["first_eligible_update_per_arm"] or trained["completed_primary_epochs"] < 3:
        raise RuntimeError("Both training and the proposed deployment must complete at least three primary epochs")
    selection = {"checkpoint": str(checkpoint.resolve()), "selection": selected, "epoch_requirement": rule,
                 "stored_learned_scalars": trained["stored_learned_scalars"], "checkpoint_bytes": checkpoint.stat().st_size,
                 "validation_selection_metric": "All-reading mean Tanimoto after three full primary epochs",
                 "inputs": ["fragment m/z", "relative fragment intensity"], "comparison_checkpoint": str(args.teacher.resolve())}
    if final_path.exists() and _load(final_path) != selection:
        raise RuntimeError("The candidate changed after holdout selection was frozen")
    write_json(final_path, selection)
    report_path = output / "test_report.json"
    if not report_path.exists():
        init_worker()
        vocabulary = _load(args.raw_cache / "raw_vocabulary.json")
        cache_report = prepare_cache(args.data, args.raw_cache, "test", vocabulary, args.workers)
        cache, _ = open_cache(args.raw_cache, "test")
        original_positions = np.load(args.raw_cache / "splits" / "test_rows.npy", allow_pickle=False)
        _, mist_positions, total = _mist_records(args.prior / "test.parquet")
        raw_positions = np.searchsorted(original_positions, cache["source_row"])
        if len(original_positions) != total or np.any(raw_positions >= total) or not np.array_equal(
                original_positions[raw_positions], cache["source_row"]):
            raise RuntimeError("Current raw holdout does not align with the original ordered 5,000 rows")
        rejected_all = np.ones(total, dtype=bool)
        rejected_all[mist_positions] = False
        rejected = rejected_all[raw_positions]
        adducts = raw_adducts(cache)
        measured, scores = {}, {}

        def record(name, encoder, batch_fn):
            probability, targets = collect_predictions(encoder.model, cache, 64, device, batch_fn)
            threshold = encoder.threshold
            scores[name] = np.zeros(total)
            scores[name][raw_positions] = _tanimoto(probability >= threshold, targets)
            report = _heldout_metrics(probability, targets, adducts, rejected, threshold, total)
            for label, mask in (("mist_supported", ~rejected_all), ("mist_rejected", rejected_all)):
                report[label].update(total_holdout_readings=int(mask.sum()), coverage=float(mask[raw_positions].sum() / mask.sum()),
                                     all_reading_tanimoto=float(scores[name][mask].mean()))
            measured[name] = report
            print(f"Heldout {name} | Tanimoto {report['all_reading_tanimoto']:.6f} | {len(cache):,}/{total:,}", flush=True)

        for label, candidate in (("widened", checkpoint), ("previous_native", args.teacher)):
            encoder = load_spectrum_encoder(candidate, device)
            record(label, encoder, native_batch)
            if label == "widened":
                record("widened_blank_peaks", encoder, _blank_native)
            del encoder
        prior_report = _load(args.pairs / "test_report.json")
        historical = prior_report["test_metrics"][prior_report["selected_arm"]]["all_reading_tanimoto"]
        baseline_reproduction = measured["previous_native"]["all_reading_tanimoto"] - historical
        override = output / "training_mode_override.json"
        audits = output / "gradient_audits.jsonl"
        recovery = {"final_training_mode": trained["mode"], "counters": trained.get("numeric_recovery", {}),
                    "mode_change": _load(override) if override.exists() else None,
                    "gradient_audits": str(audits.resolve()) if audits.exists() else None}
        pair = {"all": _paired_interval(scores["widened"], scores["previous_native"]),
                "mist_rejected": _paired_interval(scores["widened"][rejected_all], scores["previous_native"][rejected_all]),
                "mist_supported": _paired_interval(scores["widened"][~rejected_all], scores["previous_native"][~rejected_all]),
                "peak_ablation": _paired_interval(scores["widened"], scores["widened_blank_peaks"])}
        write_json(report_path, {"heldout_readings": total, "raw_coverage": cache_report, "metrics": measured,
                                "paired_comparisons": pair, "historical_baseline_tanimoto": historical,
                                "baseline_reproduction_delta": baseline_reproduction, "quality_goal_tanimoto": 0.60,
                                "goal_reached": measured["widened"]["all_reading_tanimoto"] >= 0.60,
                                "numerical_recovery": recovery,
                                "interpretation": "Reused molecule-disjoint labeled holdout; one reading per reserved molecule.",
                                "bootstrap": {"resamples": 10000, "seed": 42, "unit": "paired heldout molecule"}})
    predictions = output / "competition_fingerprints.npz"
    if not predictions.exists():
        predict(args.unlabeled_data, checkpoint, predictions, device)
    write_json(output / "result.json", {"stage": "complete", "checkpoint": str(checkpoint.resolve()),
                                       "report": str(report_path.resolve()), "competition_fingerprints": str(predictions.resolve())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("output", "raw-cache", "pairs", "teacher", "data", "unlabeled-data", "prior"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    with run_lock(args.output / "evaluation.lock"):
        evaluate(args, torch.device("cuda"))


if __name__ == "__main__":
    main()

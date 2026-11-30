"""Score frozen fingerprint checkpoints on the original 5,000-reading holdout."""

import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from .distill_expand import mist_adducts
from .encoder_training import _without_inputs
from .encoder_validation import collect_predictions, fingerprint_report
from .expanded_encoder import RawEncoder
from .finetune_data import DTYPE, _chunk_rows, _prepare_chunk, init_worker, write_json
from .finetune_mist import formula_only_batch, tensor_batch
from .hybrid_validation import (blend_auxiliary_probabilities, blend_probabilities, fingerprint_decisions, freeze_blend,
                                wait_for_auxiliary)
from .mist_encoder import MistEncoder
from .peak_bag_aux import load_peak_bag, tensor_batch as peak_tensor_batch
from .raw_spectra import open_cache, prepare_cache, raw_adducts, raw_batch


def _report(probability, targets, adducts, threshold, total):
    report = fingerprint_report(probability, targets, adducts, threshold=threshold)
    report["total_holdout_readings"] = total
    report["coverage"] = len(targets) / total
    report["all_reading_tanimoto"] = report["tanimoto"] * report["coverage"]
    return report


def _tanimoto(binary, target):
    intersection = (binary & target).sum(axis=1)
    union = (binary | target).sum(axis=1)
    return intersection / union.clip(min=1)


def _pair_summary(first, second):
    change = first - second
    if not len(change):
        return {"common_readings": 0}
    return {"common_readings": len(change), "first_tanimoto": float(first.mean()),
            "second_tanimoto": float(second.mean()), "first_minus_second": float(change.mean()),
            "fraction_first_improved": float((change > 0).mean())}


def _mist_records(path):
    records, positions = [], []
    start = 0
    for rows in _chunk_rows(path, None):
        chunk, _, _, usable = _prepare_chunk(rows, include_positions=True)
        records.append(chunk)
        positions.extend(start + index for index in usable)
        start += len(rows)
    return np.concatenate(records).astype(DTYPE, copy=False), np.asarray(positions), start


def _historical_scores(path, total):
    scores = np.full(total, np.nan)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for position, serialized in connection.execute("SELECT row_index, result FROM spectra"):
            fingerprint = json.loads(serialized).get("fingerprint")
            if fingerprint is not None:
                scores[position] = fingerprint["tanimoto"]
    return scores


def _final_unlabeled(output, config, device):
    if config is None:
        return
    from .raw_inference import predict

    selected = json.loads((output / "final_checkpoint.json").read_text(encoding="utf-8"))
    destination = output / "competition_fingerprints.npz"
    manifest = output / "final_inference.json"
    if destination.exists() and manifest.exists():
        return
    checkpoint = Path(selected["checkpoint"])
    data = Path(config["unlabeled_data"])
    predict(data, checkpoint, destination, device)
    write_json(manifest, {"checkpoint": str(checkpoint.resolve()), "data": str(data.resolve()),
                          "predictions": str(destination.resolve()), "auxiliary_selected": selected["auxiliary_selected"]})


def test(args, device):
    init_worker()
    output = args.output
    cache_root = args.raw_cache or output
    test_report = output / "test_report.json"
    enabled = output / "peak_bag_aux" / "selection_enabled.json"
    if test_report.exists():
        config = json.loads(enabled.read_text(encoding="utf-8")) if enabled.exists() else None
        _final_unlabeled(output, config, device)
        return
    payload = torch.load(output / "expanded.ckpt", map_location="cpu", weights_only=True, mmap=True)
    student = torch.load(output / "student.ckpt", map_location="cpu", weights_only=True, mmap=True)
    for stage in ("distill", "expand"):
        if not (output / f"{stage}_report.json").exists():
            raise RuntimeError("Complete both training stages before evaluating the frozen holdout")
    config, auxiliary = wait_for_auxiliary(output)
    selection_path = output / "final_checkpoint.json"
    selection = (json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else
                 freeze_blend(args.data, output, cache_root, args.eval_batch_size, device, payload, auxiliary))
    raw_encoder = RawEncoder(payload, device)
    raw_cache = prepare_cache(args.data, cache_root, "test", payload["preprocessing"], args.workers)
    raw, _ = open_cache(cache_root, "test")
    test_indices = np.load(cache_root / "splits" / "test_rows.npy", allow_pickle=False)
    total = len(test_indices)
    raw_positions = np.searchsorted(test_indices, raw["source_row"])
    size = args.eval_batch_size
    raw_names = raw_adducts(raw)
    formula_available = raw["formula"].any(axis=1)
    variants = {
        "expanded": (raw_batch, raw_encoder.threshold),
        "expanded_without_formula": (_without_inputs(raw_batch, formula=True), raw_encoder.threshold_without_formula),
        "expanded_without_peaks": (_without_inputs(raw_batch, peaks=True), raw_encoder.threshold),
        "expanded_without_formula_or_peaks": (_without_inputs(raw_batch, formula=True, peaks=True),
                                               raw_encoder.threshold_without_formula),
    }
    reports, scores = {}, {}
    raw_probabilities = {}
    for name, (batch_fn, threshold) in variants.items():
        probability, targets = collect_predictions(raw_encoder.model, raw, size, device, batch_fn)
        if name in ("expanded", "expanded_without_peaks"):
            decisions = fingerprint_decisions(probability, formula_available, threshold, raw_encoder.threshold_without_formula)
            reports[name] = _report(decisions.astype(np.uint8), targets, raw_names, 0.5, total)
            reports[name].update(threshold=threshold, threshold_without_formula=raw_encoder.threshold_without_formula)
        else:
            reports[name] = _report(probability, targets, raw_names, threshold, total)
            decisions = probability >= threshold
        scores[name] = _tanimoto(decisions, targets)
        raw_probabilities[name] = probability
        raw_targets = targets
        print(f"Test {name} | {len(targets):,}/{total:,} readings | mean Tanimoto {scores[name].mean():.5f}", flush=True)
    del raw_encoder
    original, mist_positions, prior_total = _mist_records(args.prior / "test.parquet")
    if prior_total != total:
        raise RuntimeError("Preserved test indices and the previous holdout have different counts")
    mist_names = mist_adducts(original)
    comparison = json.loads((output / "teacher_comparison.json").read_text(encoding="utf-8"))
    teacher = comparison["models"][comparison["selected"]]
    mist_models = {
        "student": (output / "student.ckpt", student["selection"]["validation"]["threshold"]),
        "teacher": (Path(teacher["checkpoint"]), teacher["validation"]["threshold"]),
    }
    for name, (path, threshold) in mist_models.items():
        encoder = MistEncoder(path, device).materialize_for_inference()
        probability, targets = collect_predictions(encoder.model, original, size, device, tensor_batch)
        reports[name] = _report(probability, targets, mist_names, threshold, total)
        scores[name] = _tanimoto(probability >= threshold, targets)
        print(f"Test {name} | {len(targets):,}/{total:,} readings | mean Tanimoto {scores[name].mean():.5f}", flush=True)
        del encoder
    _, raw_common, mist_common = np.intersect1d(raw_positions, mist_positions, return_indices=True)
    newly_covered = np.setdiff1d(raw_positions, mist_positions, assume_unique=True)
    new_mask = np.isin(raw_positions, newly_covered)
    pairs = {
        "student_vs_teacher": _pair_summary(scores["student"], scores["teacher"]),
        "expanded_vs_teacher": _pair_summary(scores["expanded"][raw_common], scores["teacher"][mist_common]),
        "expanded_vs_without_peaks": _pair_summary(scores["expanded"], scores["expanded_without_peaks"]),
        "expanded_without_formula_vs_without_formula_or_peaks": _pair_summary(
            scores["expanded_without_formula"], scores["expanded_without_formula_or_peaks"]),
    }
    if selection["hybrid_selected"]:
        student_model = MistEncoder(output / "student.ckpt", device).materialize_for_inference()
        student_probability, _ = collect_predictions(student_model.model, original, size, device, tensor_batch,
                                                      autocast=False)
        retained = formula_available[raw_common]
        frozen = selection["selected"]
        weight = frozen["student_weight"]
        threshold = frozen["threshold"]
        masked_threshold = selection["threshold_without_formula"]
        full_raw = raw_probabilities["expanded"]
        raw_masked = raw_probabilities["expanded_without_formula"]
        raw_blank = raw_probabilities["expanded_without_peaks"]
        raw_blank_masked = raw_probabilities["expanded_without_formula_or_peaks"]
        student_positions = raw_common[retained]
        student_subset = student_probability[mist_common[retained]]
        standard = selection["two_way"]
        probabilities = blend_probabilities(full_raw, student_subset, student_positions, standard["student_weight"])
        decisions = fingerprint_decisions(probabilities, formula_available, standard["threshold"],
                                          selection["raw_validation_without_formula"]["threshold"])
        reports["two_way"] = _report(decisions.astype(np.uint8), raw_targets, raw_names, 0.5, total)
        reports["two_way"].update(threshold=standard["threshold"], student_weight=standard["student_weight"])
        scores["two_way"] = _tanimoto(decisions, raw_targets)
        aux_selected = selection["auxiliary_selected"]
        if aux_selected:
            bundle = torch.load(selection["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
            chosen_aux = bundle["peak_bag"]
            peak_model = load_peak_bag(chosen_aux, device)

            def blank_peak_batch(cache, indices, device):
                return peak_tensor_batch(cache, indices, device, blank_peaks=True)

            peak_probability, _ = collect_predictions(peak_model, raw, size, device, peak_tensor_batch, autocast=False)
            peak_blank, _ = collect_predictions(peak_model, raw, size, device, blank_peak_batch, autocast=False)
            peak_threshold = chosen_aux["validation"]["validation"]["threshold"]
            reports["peak_bag"] = _report(peak_probability, raw_targets, raw_names, peak_threshold, total)
            reports["peak_bag_without_peaks"] = _report(peak_blank, raw_targets, raw_names, peak_threshold, total)
            scores["peak_bag"] = _tanimoto(peak_probability >= peak_threshold, raw_targets)
            scores["peak_bag_without_peaks"] = _tanimoto(peak_blank >= peak_threshold, raw_targets)
            pairs["peak_bag_vs_without_peaks"] = _pair_summary(scores["peak_bag"], scores["peak_bag_without_peaks"])
            actual_weight, missing_weight = frozen["auxiliary_weight"], frozen["auxiliary_weight_without_formula"]
            full_raw = blend_auxiliary_probabilities(full_raw, peak_probability, formula_available, actual_weight, missing_weight)
            raw_blank = blend_auxiliary_probabilities(raw_blank, peak_blank, formula_available, actual_weight, missing_weight)
            raw_masked = (1 - missing_weight) * raw_masked + missing_weight * peak_probability
            raw_blank_masked = (1 - missing_weight) * raw_blank_masked + missing_weight * peak_blank
            del peak_model, bundle
        mixed = blend_probabilities(full_raw, student_subset,
                                    raw_common[retained], weight)
        decisions = fingerprint_decisions(mixed, formula_available, threshold, masked_threshold)
        reports["hybrid"] = _report(decisions.astype(np.uint8), raw_targets, raw_names, 0.5, total)
        reports["hybrid"].update(threshold=threshold, threshold_without_formula=masked_threshold,
                                 student_weight=weight, student_routed_readings=int(retained.sum()) if weight else 0,
                                 raw_only_readings=len(raw) - (int(retained.sum()) if weight else 0))
        if aux_selected:
            reports["hybrid"].update(auxiliary_weight=actual_weight, auxiliary_weight_without_formula=missing_weight)
        routed = np.zeros(len(raw), dtype=bool)
        routed[student_positions] = bool(weight)
        for name, report in reports["hybrid"]["per_adduct"].items():
            report["student_routed_readings"] = int(np.count_nonzero((raw_names == name) & routed))
            report["raw_only_readings"] = report["spectra"] - report["student_routed_readings"]
        student_blank, _ = collect_predictions(student_model.model, original, size, device, formula_only_batch, autocast=False)
        mixed_blank = blend_probabilities(raw_blank, student_blank[mist_common[retained]], student_positions, weight)
        blank_decisions = fingerprint_decisions(mixed_blank, formula_available, threshold, masked_threshold)
        reports["hybrid_without_peaks"] = _report(blank_decisions.astype(np.uint8), raw_targets, raw_names, 0.5, total)
        reports["hybrid_without_peaks"].update(threshold=threshold, threshold_without_formula=masked_threshold)
        reports["hybrid_without_formula"] = _report(raw_masked, raw_targets, raw_names, masked_threshold, total)
        reports["hybrid_without_formula_or_peaks"] = _report(raw_blank_masked, raw_targets, raw_names, masked_threshold, total)
        scores["hybrid"] = _tanimoto(decisions, raw_targets)
        scores["hybrid_without_peaks"] = _tanimoto(blank_decisions, raw_targets)
        scores["hybrid_without_formula"] = _tanimoto(raw_masked >= masked_threshold, raw_targets)
        scores["hybrid_without_formula_or_peaks"] = _tanimoto(raw_blank_masked >= masked_threshold, raw_targets)
        pairs["hybrid_vs_expanded"] = _pair_summary(scores["hybrid"], scores["expanded"])
        pairs["hybrid_vs_two_way"] = _pair_summary(scores["hybrid"], scores["two_way"])
        pairs["hybrid_vs_without_peaks"] = _pair_summary(scores["hybrid"], scores["hybrid_without_peaks"])
        pairs["hybrid_without_formula_vs_without_formula_or_peaks"] = _pair_summary(
            scores["hybrid_without_formula"], scores["hybrid_without_formula_or_peaks"])
        pairs["hybrid_vs_teacher"] = _pair_summary(scores["hybrid"][raw_common], scores["teacher"][mist_common])
        print(f"Test hybrid | {len(raw):,}/{total:,} readings | mean Tanimoto {scores['hybrid'].mean():.5f} | "
              f"{retained.sum():,} student-routed readings", flush=True)
    historical = args.prior / "finetuned.sqlite"
    if historical.exists():
        prior_scores = _historical_scores(historical, total)[raw_positions]
        common = np.isfinite(prior_scores)
        pairs["expanded_vs_prior_finetuned_report"] = _pair_summary(scores["expanded"][common], prior_scores[common])
    result = {"holdout_readings": total, "raw_cache": raw_cache, "selected_teacher": comparison["selected"],
              "final_checkpoint": selection["checkpoint"], "hybrid_selected_on_validation": selection["hybrid_selected"],
              "auxiliary_selected_on_validation": selection["auxiliary_selected"],
              "validation_selection": str((output / "final_checkpoint.json").resolve()),
              "metrics": reports, "paired_comparisons": pairs, "newly_covered_readings": len(newly_covered),
              "newly_covered_mean_tanimoto": float(scores["expanded"][new_mask].mean()) if new_mask.any() else None}
    write_json(test_report, result)
    _final_unlabeled(output, config, device)

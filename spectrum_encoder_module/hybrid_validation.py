"""Fit and freeze raw/student blending on the saved all-adduct validation readings."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import sleep

import numpy as np
import torch

from .encoder_validation import CALIBRATION_THRESHOLDS, collect_predictions, fingerprint_report
from .expanded_encoder import RawEncoder
from .finetune_data import COLUMNS, _prepare_chunk, _project_rows, init_worker, write_json
from .finetune_mist import atomic_save, tensor_batch
from .hybrid_encoder import HYBRID_ARCHITECTURE
from .mist_encoder import MistEncoder
from .peak_bag_aux import load_peak_bag, tensor_batch as peak_tensor_batch
from .raw_spectra import open_cache, raw_adducts, raw_batch


STUDENT_WEIGHTS = tuple(np.linspace(0, 1, 11).tolist())
AUXILIARY_WEIGHTS = (0, 0.25, 0.5, 0.75, 1.0)


def wait_for_auxiliary(output):
    directory = output / "peak_bag_aux"
    enabled = directory / "selection_enabled.json"
    if not enabled.exists():
        return None, None
    config = json.loads(enabled.read_text(encoding="utf-8"))
    cutoff = datetime.fromisoformat(config["deadline"])
    status_path = directory / "coordinator_status.json"
    announced = False
    while datetime.now(cutoff.tzinfo) < cutoff:
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        if status.get("stage") in {"complete", "deadline", "worker_failed", "pilot_stalled"}:
            break
        if not announced:
            print(f"Waiting for the isolated CPU peak-bag candidate through {cutoff.isoformat()}", flush=True)
            announced = True
        sleep(20)
    path = directory / "peak_bag.ckpt"
    candidate = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
    return config, candidate


def _source_identity(path):
    status = path.stat()
    return {"path": str(path.resolve()), "bytes": status.st_size, "modified_ns": status.st_mtime_ns}


def prepare_student_validation(data, output, cache_root, batch_size):
    validation, metadata = open_cache(cache_root, "validation")
    path = output / "blend_student_validation.npz"
    checkpoint = output / "student.ckpt"
    identity = json.dumps({"data": _source_identity(data), "student": _source_identity(checkpoint),
                           "raw_validation": _source_identity(cache_root / "raw_validation.bin")}, sort_keys=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if cache["identity"].item() == identity:
                return cache["positions"], cache["probabilities"]
    if metadata["source"] != _source_identity(data):
        raise RuntimeError("Student validation requires the same source as the raw validation cache")
    init_worker()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    encoder = MistEncoder(checkpoint, device).materialize_for_inference()
    rows = np.asarray(validation["source_row"], dtype=np.int64)
    aligned_indices, chunks = [], []
    offset = 0
    for table in _project_rows(data, rows, COLUMNS):
        for batch in table.to_batches(max_chunksize=256):
            records, _, _, positions = _prepare_chunk(batch.to_pylist(), include_positions=True)
            if len(positions):
                retained = np.asarray(positions, dtype=np.int64)
                retained = validation["formula"][offset + retained].any(axis=1)
                records = records[retained]
                if len(records):
                    aligned_indices.extend(offset + np.asarray(positions, dtype=np.int64)[retained])
                    chunks.append(collect_predictions(encoder.model, records, batch_size, device, tensor_batch)[0])
            offset += len(batch)
    if offset != len(rows) or not chunks:
        raise RuntimeError("Student validation predictions did not align with raw cache source rows")
    positions = np.asarray(aligned_indices, dtype=np.int64)
    probabilities = np.concatenate(chunks)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, identity=np.asarray(identity), positions=positions, probabilities=probabilities)
    temporary.replace(path)
    print(f"Cached student probabilities for {len(positions):,}/{len(rows):,} validation readings", flush=True)
    return positions, probabilities


def blend_probabilities(raw, student, positions, student_weight):
    if student_weight == 0:
        return raw
    result = raw.copy()
    result[positions] = (1 - student_weight) * raw[positions] + student_weight * student
    return result


def fingerprint_decisions(probabilities, formula_available, threshold, threshold_without_formula):
    thresholds = np.where(formula_available, threshold, threshold_without_formula)
    return probabilities >= thresholds[:, None]


def blend_auxiliary_probabilities(raw, auxiliary, formula_available, weight, weight_without_formula):
    weights = np.where(formula_available, weight, weight_without_formula).astype(np.float32)[:, None]
    return (1 - weights) * raw + weights * auxiliary


def _sweep(probability, target, formula_available, thresholds, threshold_without_formula):
    target_count = np.count_nonzero(target, axis=1)
    results = []
    for threshold in thresholds:
        predicted = fingerprint_decisions(probability, formula_available, threshold, threshold_without_formula)
        intersection = np.count_nonzero(predicted & target, axis=1)
        union = np.count_nonzero(predicted, axis=1) + target_count - intersection
        results.append({"threshold": threshold, "tanimoto": float((intersection / union.clip(min=1)).mean())})
    return results


def freeze_blend(data, output, cache_root, batch_size, device, payload, auxiliary=None):
    validation, metadata = open_cache(cache_root, "validation")
    positions, student = prepare_student_validation(data, output, cache_root, batch_size)
    raw_encoder = RawEncoder(payload, device)
    raw, target = collect_predictions(raw_encoder.model, validation, batch_size, device, raw_batch)
    formula_available = validation["formula"].any(axis=1)
    masked_threshold = raw_encoder.threshold_without_formula
    raw_threshold = raw_encoder.threshold
    names = raw_adducts(validation)
    total = metadata["selected_spectra"]
    thresholds = sorted(set(CALIBRATION_THRESHOLDS) | {raw_threshold})
    results = []
    for weight in STUDENT_WEIGHTS:
        predictions = blend_probabilities(raw, student, positions, weight)
        sweep = _sweep(predictions, target, formula_available, thresholds, masked_threshold)
        best = max(sweep, key=lambda item: item["tanimoto"])
        results.append({"student_weight": weight, **best, "all_reading_tanimoto": best["tanimoto"] * len(raw) / total,
                        "threshold_sweep": sweep})
    raw_only = results[0]
    raw_deployed = next(item for item in raw_only["threshold_sweep"] if item["threshold"] == raw_threshold)
    raw_deployed = {**raw_deployed, "student_weight": 0,
                    "all_reading_tanimoto": raw_deployed["tanimoto"] * len(raw) / total}
    best = max(results, key=lambda item: item["all_reading_tanimoto"])
    improved = best["student_weight"] > 0 and best["all_reading_tanimoto"] > raw_only["all_reading_tanimoto"]
    two_way = best if improved else raw_deployed
    selected = two_way
    chosen_probability = blend_probabilities(raw, student, positions, selected["student_weight"])
    auxiliary_results = None
    auxiliary_selected = False
    if auxiliary is not None:
        auxiliary_model = load_peak_bag(auxiliary, device)
        aux_probability, _ = collect_predictions(auxiliary_model, validation, batch_size, device, peak_tensor_batch,
                                                 autocast=False)

        def without_formula(cache, indices, device):
            batch, target = raw_batch(cache, indices, device)
            batch["formula"].zero_()
            return batch, target

        raw_masked, _ = collect_predictions(raw_encoder.model, validation, batch_size, device, without_formula)
        all_available = np.ones(len(raw), dtype=bool)
        masked_choices = []
        for weight in AUXILIARY_WEIGHTS:
            scores = _sweep((1 - weight) * raw_masked + weight * aux_probability, target, all_available,
                            sorted(set(thresholds) | {masked_threshold}), masked_threshold)
            masked_choices.append({"auxiliary_weight": weight, **max(scores, key=lambda item: item["tanimoto"])})
        masked_best = max(masked_choices, key=lambda item: item["tanimoto"])
        candidates = []
        aux_weight_without_formula = masked_best["auxiliary_weight"]
        threshold_without_formula = masked_best["threshold"]
        if aux_weight_without_formula and masked_best["tanimoto"] > masked_choices[0]["tanimoto"]:
            for aux_weight in AUXILIARY_WEIGHTS:
                mixed_raw = blend_auxiliary_probabilities(raw, aux_probability, formula_available, aux_weight,
                                                         aux_weight_without_formula)
                for student_weight in STUDENT_WEIGHTS:
                    probabilities = blend_probabilities(mixed_raw, student, positions, student_weight)
                    sweep = _sweep(probabilities, target, formula_available, thresholds, threshold_without_formula)
                    best_threshold = max(sweep, key=lambda row: row["tanimoto"])
                    candidates.append({"auxiliary_weight": aux_weight, "student_weight": student_weight, **best_threshold,
                                       "all_reading_tanimoto": best_threshold["tanimoto"] * len(raw) / total})
        best_aux = max(candidates, key=lambda row: row["all_reading_tanimoto"]) if candidates else None
        baseline = max(two_way["all_reading_tanimoto"], raw_only["all_reading_tanimoto"])
        if best_aux is not None and best_aux["all_reading_tanimoto"] > baseline:
            auxiliary_selected = True
            selected = {**best_aux, "auxiliary_weight_without_formula": aux_weight_without_formula,
                        "threshold_without_formula": threshold_without_formula}
            mixed_raw = blend_auxiliary_probabilities(raw, aux_probability, formula_available,
                                                     selected["auxiliary_weight"], aux_weight_without_formula)
            chosen_probability = blend_probabilities(mixed_raw, student, positions, selected["student_weight"])
        auxiliary_results = {"formula_masked_choices": masked_choices, "best_formula_masked": masked_best,
                             "formula_aware_candidates": candidates, "best_formula_aware": best_aux,
                             "checkpoint_validation": auxiliary["validation"], "selected": auxiliary_selected}
    improved = improved or auxiliary_selected
    selection = {"architecture": HYBRID_ARCHITECTURE if improved else "mist_raw_peaks",
                 "checkpoint": str((output / ("final_encoder.ckpt" if improved else "expanded.ckpt")).resolve()),
                 "hybrid_selected": improved, "selected": selected, "two_way": two_way,
                 "auxiliary": auxiliary_results, "auxiliary_selected": auxiliary_selected,
                 "raw_only": raw_only, "raw_checkpoint": raw_deployed, "candidates": results,
                 "student_supported_readings": len(positions),
                 "raw_usable_readings": len(raw), "all_validation_readings": total,
                 "threshold_without_formula": selected.get("threshold_without_formula", masked_threshold),
                 "validation_without_formula": (auxiliary_results["best_formula_masked"] if auxiliary_selected
                                                else payload["selection"]["validation_without_formula"]),
                 "raw_validation_without_formula": payload["selection"]["validation_without_formula"],
                 "calibration": "Saved compound-disjoint validation only, with unused readings scored zero."}
    decision = fingerprint_decisions(chosen_probability, formula_available, selected["threshold"],
                                     selection["threshold_without_formula"])
    selection["selected"]["per_adduct"] = fingerprint_report(decision.astype(np.uint8), target, names,
                                                               threshold=0.5)["per_adduct"]
    if improved:
        packed = torch.load(output / "student.ckpt", map_location="cpu", weights_only=True, mmap=True)
        bundle = {"architecture": HYBRID_ARCHITECTURE, "expanded": payload, "student": packed,
                  "blend": {key: selected[key] for key in ("student_weight", "threshold", "auxiliary_weight",
                             "threshold_without_formula", "auxiliary_weight_without_formula") if key in selected},
                  "selection": selection}
        if auxiliary_selected:
            bundle["peak_bag"] = auxiliary
        atomic_save(bundle, output / "final_encoder.ckpt")
    write_json(output / "final_checkpoint.json", selection)
    print(f"Validation frozen | raw {raw_only['all_reading_tanimoto']:.5f} | selected "
          f"{selected['all_reading_tanimoto']:.5f} | student weight {selected['student_weight']:g} | "
          f"{len(positions):,}/{total:,} accepted by both adapters", flush=True)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-cache", required=True, type=Path)
    parser.add_argument("--batch-size", default=64, type=int)
    args = parser.parse_args()
    prepare_student_validation(args.data, args.output, args.raw_cache, args.batch_size)


if __name__ == "__main__":
    main()

"""Test whether aligned training-library fragments can recover missing MIST bits."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rdkit import rdBase
import torch

from SMILES_decoder_module.fingerprint import FP_BITS
from .casmi_formula import ADDUCT_MASS, PROTON, formula_mass
from .casmi_fragment_data import canonical_formula, fragment_bank
from .casmi_library import _peaks
from .casmi_library_benchmark import DATA, MEASUREMENTS
from .casmi_scoring import connectivity_key
from .finetune_data import KEY, LABEL, _project_rows, write_json
from .msgpt_input_audit import bit_counts, predictions
from .peak_group_data import SEED, sources
from .peak_group_mist import load_model
from .peak_group_retrieval import alignment


# Common small compositional changes. Search both directions and preserve exact-mass analogs.
SHIFT_FORMULAS = ("H2", "C", "CH2", "O", "H2O", "C2H2", "CO", "C2H4", "CH2O", "C2H2O", "C3H6")
SHIFTS = np.array([0.0, *(sign * formula_mass(formula) for formula in SHIFT_FORMULAS for sign in (-1, 1))])
REFERENCE_COLUMNS = ("adduct", "precursor_mz", KEY, LABEL, "molecular_formula",
                     "ms2_mzs", "ms2_normalized_intensities")


def query_spectrum(row):
    precursor = row["precursor_mz"]
    if not precursor or not np.isfinite(precursor) or row["adduct"] not in ADDUCT_MASS:
        return None
    mz, weight = _peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], precursor)
    return (mz, weight, precursor) if len(mz) >= 4 else None


def training_matches(path, rows, excluded, *, max_neighbors=4, min_score=0.50):
    queries = [query_spectrum(row) for row in rows]
    by_adduct = defaultdict(list)
    for i, (row, query) in enumerate(zip(rows, queries, strict=True)):
        if query:
            by_adduct[row["adduct"]].extend((query[2] + delta, i) for delta in SHIFTS)
    search = {}
    for adduct, entries in by_adduct.items():
        ordered = sorted(entries)
        search[adduct] = np.asarray([mass for mass, _ in ordered]), [i for _, i in ordered]

    matches = [dict() for _ in rows]
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=32768, columns=REFERENCE_COLUMNS):
            adducts = batch.column(0).to_numpy(zero_copy_only=False)
            precursors = batch.column(1).to_numpy(zero_copy_only=False)
            for adduct, (masses, query_ids) in search.items():
                indices = np.flatnonzero((adducts == adduct) & np.isfinite(precursors) & (precursors > 0))
                measured = precursors[indices]
                tolerance = np.maximum(0.015, measured * 30e-6)
                lo = np.searchsorted(masses, measured - tolerance)
                hi = np.searchsorted(masses, measured + tolerance, side="right")
                for pos in np.flatnonzero(hi > lo):
                    index = int(indices[pos])
                    raw_key = batch.column(2)[index].as_py()
                    smiles = batch.column(3)[index].as_py()
                    if not raw_key or raw_key in excluded or not smiles:
                        continue
                    precursor = float(measured[pos])
                    mz, weights = _peaks(batch.column(5)[index].as_py(), batch.column(6)[index].as_py(), precursor)
                    if len(mz) < 4:
                        continue
                    ref = (mz, weights, precursor)
                    for query_id in query_ids[lo[pos]:hi[pos]]:
                        query = queries[query_id]
                        if np.array_equal(query[0], mz) and np.array_equal(query[1], weights):
                            continue
                        score, pairs = alignment(query, ref)
                        if score < min_score or len(pairs) < 4 or sum(match[3] == 0 for match in pairs) < 2:
                            continue
                        group = matches[query_id]
                        if len(group) == max_neighbors and score < min(item[0] for item in group.values()):
                            continue
                        key = connectivity_key(smiles)
                        if not key or key in excluded:
                            continue
                        if key in group and score <= group[key][0]:
                            continue
                        formula = batch.column(4)[index].as_py()
                        group[key] = (score, smiles, canonical_formula(formula), ref, pairs)
                        if len(group) > max_neighbors:
                            del group[min(group, key=lambda key: group[key][0])]
    return queries, matches


def fragment_support(row, query, matches):
    """Transfer positive bits common to plausible fragments at directly matched peaks."""
    weight_by_bit = np.zeros(FP_BITS, dtype=np.float32)
    if not matches:
        return weight_by_bit
    proton = -PROTON if row["adduct"].endswith("-") else PROTON
    ion_shifts = np.array([proton, ADDUCT_MASS[row["adduct"]]])
    for score, smiles, formula, ref, pairs in matches.values():
        bank = fragment_bank(smiles, formula)
        if bank is None:
            continue
        masses, formulas, fingerprints = bank
        fragment_mz = masses[:, None] + ion_shifts
        for _, q, j, mode in pairs:
            if mode:
                continue
            observed = ref[0][j]
            plausible = (np.abs(fragment_mz - observed) <= max(0.012, observed * 25e-6)).any(axis=1)
            if not plausible.any():
                continue
            common = np.unpackbits(np.bitwise_and.reduce(fingerprints[plausible]))
            ambiguity = len(np.unique(formulas[plausible], axis=0))
            strength = score * query[1][q] / np.sqrt(ambiguity)
            np.maximum(weight_by_bit, common * strength, out=weight_by_bit)
    return weight_by_bit


def calibrate_strength(probabilities, target, support, threshold):
    logit = np.log(np.clip(probabilities, 1e-6, 1 - 1e-6) / np.clip(1 - probabilities, 1e-6, 1))
    cutoff = np.log(threshold / (1 - threshold))
    return {strength: bit_counts(logit + strength * support > cutoff, target)
            for strength in (0, 2, 4, 8, 12, 16, 24)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("experiments/results")
    parser.add_argument("--reference", type=Path, default=base / "analog_fp_smoke_buddy_formulas" / "molecules.json")
    parser.add_argument("--audit", type=Path, default=base / "msgpt_input_audit" / "fingerprints.npz")
    parser.add_argument("--output", type=Path, default=base / "training_library_hint_smoke")
    parser.add_argument("--validation-size", type=int, default=192)
    args = parser.parse_args()

    test = json.loads(args.reference.read_text())
    data = sources()
    rng = np.random.default_rng(SEED)
    validation = np.sort(rng.choice(len(data["validation"]), args.validation_size, replace=False))
    valid_ids = data["validation"].data["source_rows"][validation].tolist()
    test_ids = [row["source_row"] for row in test]
    source_ids = valid_ids + test_ids
    sorted_ids = np.unique(source_ids)
    records = [row for part in _project_rows(DATA, sorted_ids, [*MEASUREMENTS, KEY, LABEL])
               for row in part.to_pylist()]
    by_id = dict(zip(sorted_ids, records, strict=True))
    rows = [by_id[i] for i in source_ids]
    excluded = {row[KEY] for row in rows} | {connectivity_key(row[LABEL]) for row in rows}
    print(f"Scanning official training spectra for {len(rows)} validation and test queries", flush=True)
    queries, matches = training_matches(DATA, rows, excluded)
    counts = np.array([len(group) for group in matches])
    print(f"Retrieved analogs for {int((counts > 0).sum())}/{len(rows)} queries", flush=True)
    with rdBase.BlockLogs():
        hints = np.stack([fragment_support(row, query, group)
                          for row, query, group in zip(rows, queries, matches, strict=True)])

    torch.set_num_threads(4)
    model, threshold = load_model()
    model.eval()
    probabilities, target = predictions(model, data["validation"], validation)
    split = len(validation)
    validation_results = calibrate_strength(probabilities, target, hints[:split], threshold)
    strength = max(validation_results, key=lambda item: validation_results[item]["tanimoto"])
    with np.load(args.audit, allow_pickle=False) as audit:
        if not np.array_equal(audit["source_rows"], test_ids):
            raise ValueError("Input audit and structure benchmark use different test rows.")
        probabilities, target, baseline = audit["probabilities"], audit["target"], audit["deployed"]
    test_hints = hints[split:]
    logit = np.log(np.clip(probabilities, 1e-6, 1 - 1e-6) / np.clip(1 - probabilities, 1e-6, 1))
    hinted = baseline | (logit + strength * test_hints > np.log(threshold / (1 - threshold)))
    added = hinted & ~baseline
    covered = test_hints.any(axis=1)
    missed = target & ~baseline
    supported = test_hints > 0
    report = dict(
        molecules=len(test), validation_spectra=split, boost=strength,
        test_with_analog=int((counts[split:] > 0).sum()), test_with_fragment_bits=int(covered.sum()),
        supported_true_missing_bits=int((supported & missed).sum()), missing_bits=int(missed.sum()),
        supported_wrong_bits=int((supported & ~target & ~baseline).sum()),
        restored_true_bits=int((added & target).sum()), added_wrong_bits=int((added & ~target).sum()),
        baseline=bit_counts(baseline, target), hinted=bit_counts(hinted, target), validation=validation_results,
    )
    if covered.any():
        report["covered_baseline"] = bit_counts(baseline[covered], target[covered])
        report["covered_hinted"] = bit_counts(hinted[covered], target[covered])
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", report)
    np.savez_compressed(args.output / "fingerprints.npz", source_rows=np.asarray(test_ids),
                        hinted=hinted, support=test_hints, baseline=baseline)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

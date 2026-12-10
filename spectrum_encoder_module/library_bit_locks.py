"""Compare selective library bit additions against frozen MIST at matched decode budgets."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from rdkit import rdBase
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from SMILES_decoder_module.fingerprint import FP_BITS
from SMILES_decoder_module.generate import MSGPTDecoder, supports_formula
from .analog_fingerprint import FORMULA_COUNT, NEIGHBORS, decode_arm
from .analog_fingerprint_data import cohort, fingerprint
from .buddy_formula import annotate, infer_buddy_formulas
from .casmi_formula import formula_mass
from .casmi_formula_priors import csv_stream
from .casmi_fragment_data import canonical_formula
from .casmi_library_benchmark import ARTIFACTS, MEASUREMENTS
from .casmi_scoring import RANK_LIMIT, connectivity_key
from .finetune_data import KEY, LABEL, write_json
from .library_hint_smoke import fragment_support, query_spectrum
from .msgpt_input_audit import bit_counts, predictions
from .peak_group_data import ROOT, SEED, rows_at, sources
from .peak_group_mist import load_model
from .peak_group_retrieval import ReferenceLibrary
from .wide_native_lock import run_lock


CATALOGS = ARTIFACTS / "casmi_formula_priors"
MODELS = ARTIFACTS / "casmi_distilled_release" / "models"
ARMS = ("mist", "catalog_locks", "catalog_and_spectral_locks")
CUTOFFS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99)
CATALOG_INPUTS = (
    ("coconut_csv_lite-12-2026.zip", "molecular_formula", "canonical_smiles", "standard_inchi_key"),
    ("PubChemLite_exposomics_20260828.csv", "MolecularFormula", "SMILES", "FirstBlock"),
)


def read_catalogs(directory, wanted, excluded):
    structures = defaultdict(dict)
    coverage = {}
    keys_by_source = []
    for filename, formula_column, smiles_column, key_column in CATALOG_INPUTS:
        print(f"Scanning {filename} for {len(wanted):,} prompt formulas", flush=True)
        source_keys = set()
        with csv_stream(directory / filename) as stream, rdBase.BlockLogs():
            for row in csv.DictReader(stream):
                formula = row[formula_column]
                smiles = row[smiles_column]
                if formula not in wanted or not smiles or "." in smiles:
                    continue
                raw_key = row[key_column].partition("-")[0]
                if raw_key in excluded:
                    continue
                key = connectivity_key(smiles)
                if key is None or key in excluded:
                    continue
                source_keys.add(key)
                structures[formula].setdefault(key, smiles)
        coverage[filename] = len(source_keys)
        print(f"{filename} supplied {len(source_keys):,} distinct candidate connectivities", flush=True)
        keys_by_source.append(source_keys)
    coverage["distinct_connectivities"] = len(set.union(*keys_by_source))
    tables = {formula: np.stack([fingerprint(smiles) for _, smiles in sorted(rows.items())])
              for formula, rows in structures.items()}
    return tables, coverage


def massbank_references(path, excluded):
    """Adapt MassBank record archives to the existing spectral index."""
    if path is None:
        return
    with ZipFile(path) as archive, rdBase.BlockLogs():
        for member in archive.namelist():
            if not Path(member).name.startswith("MSBNK-") or not member.endswith(".txt"):
                continue
            fields, peaks, in_peaks = {}, [], False
            with archive.open(member) as record:
                for line in record:
                    text = line.decode("utf-8", errors="replace").strip()
                    if text == "//":
                        break
                    if in_peaks and text:
                        mz, intensity, *_ = text.split()
                        peaks.append((float(mz), float(intensity)))
                    elif text.startswith("PK$PEAK:"):
                        in_peaks = True
                    else:
                        field, _, value = text.partition(": ")
                        fields.setdefault(field, value)
                        if field in ("AC$MASS_SPECTROMETRY", "MS$FOCUSED_ION"):
                            subfield, _, content = value.partition(" ")
                            fields[subfield] = content
            if fields.get("MS_TYPE") != "MS2" or fields.get("ION_TYPE", "LC-ESI") == "EI":
                continue
            if re.search(r"\bGC[-/ ]", fields.get("INSTRUMENT_TYPE", "")):
                continue
            reference = ReferenceLibrary.parse_reference(
                {"metadata": {"SMILES": fields.get("CH$SMILES"), "ADDUCT": fields.get("PRECURSOR_TYPE"),
                              "PEPMASS": fields.get("PRECURSOR_M/Z")}, "peaks": peaks}, excluded)
            if reference is not None:
                yield reference


def catalog_evidence(probability, candidates):
    zeros = np.zeros(FP_BITS, dtype=np.float32)
    if candidates is None:
        return zeros, zeros, 0.0, 0
    sizes = candidates.sum(axis=1)
    intersection = candidates @ probability
    similarity = intersection / np.maximum(probability.sum() + sizes - intersection, 1)
    top = np.argsort(-similarity, kind="stable")[:24]
    weights = np.exp(8 * (similarity[top] - similarity[top[0]]))
    return (np.average(candidates[top], axis=0, weights=weights), candidates.mean(axis=0),
            float(similarity[top[0]]), len(candidates))


def spectral_evidence(library, reading, key):
    query = query_spectrum(reading)
    strengths = []
    if query is not None:
        neighbors = library.neighbors(query, reading["adduct"], key, limit=8, shortlist=96, min_score=0.30)
        for score, index, pairs in neighbors:
            if sum(mode == 0 for *_, mode in pairs) < 2:
                continue
            ref_key, smiles, formula, _, spectrum = library.references[index]
            strengths.append(fragment_support(reading, query, {ref_key: (score, smiles, formula, spectrum, pairs)}))
    if not strengths:
        empty = np.zeros(FP_BITS, dtype=np.float32)
        return empty, empty, 0
    values = np.stack(strengths)
    strongest = values.max(axis=0)
    second = np.partition(values, -2, axis=0)[-2] if len(values) > 1 else np.zeros_like(strongest)
    return strongest, second, len(strengths)


def feature_rows(probability, base, catalog, spectral, include_spectra):
    top, prevalence, best, count = catalog
    strongest, second, neighbors = spectral
    support = (top > 0) | (prevalence > 0)
    if include_spectra:
        support |= strongest > 0
    columns = np.flatnonzero(support & ~base)
    p = np.clip(probability[columns], 1e-6, 1 - 1e-6)
    constant = np.ones(len(columns), dtype=np.float32)
    features = [np.log(p / (1 - p)), top[columns], prevalence[columns],
                best * constant, math.log1p(count) * constant]
    if include_spectra:
        features.extend((strongest[columns], second[columns], math.log1p(neighbors) * constant))
    return columns, np.column_stack(features).astype(np.float32)


def select_threshold(score, correct, molecule):
    options = []
    for cutoff in CUTOFFS:
        selected = score >= cutoff
        count = int(selected.sum())
        right = int(correct[selected].sum())
        molecules = int(np.unique(molecule[selected]).size)
        precision = right / count if count else None
        options.append(dict(cutoff=cutoff, bits=count, correct=right, molecules=molecules, precision=precision))
    eligible = [row for row in options if row["bits"] >= 20 and row["molecules"] >= 5
                and row["precision"] >= 0.90]
    cutoff = max(eligible, key=lambda row: (row["bits"], row["precision"]))["cutoff"] if eligible else None
    return cutoff, options


def transitions(indices, start, stop):
    return (indices >= start) & (indices < stop)


def gate(features, prompt_idx, bit_idx, molecule_idx, base, truth, bounds):
    fit_end, cal_end = bounds
    fit = molecule_idx < fit_end
    cal = transitions(molecule_idx, fit_end, cal_end)
    test = molecule_idx >= cal_end
    correct = truth[molecule_idx, bit_idx]
    locks = np.zeros_like(base)
    if not fit.any() or np.unique(correct[fit]).size < 2:
        return locks, dict(cutoff=None, reason="insufficient classes in gate fitting candidates")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
    model.fit(features[fit], correct[fit])
    scores = model.predict_proba(features[cal])[:, 1] if cal.any() else np.empty(0)
    cutoff, curve = select_threshold(scores, correct[cal], molecule_idx[cal])
    if cutoff is not None and test.any():
        accepted = model.predict_proba(features[test])[:, 1] >= cutoff
        locks[prompt_idx[test][accepted], bit_idx[test][accepted]] = True
    return locks, dict(cutoff=cutoff, calibration=curve, fit_candidates=int(fit.sum()),
                       test_candidates=int(test.sum()))


def decode_summary(result):
    rr = np.array([1 / row["rank"] if row["rank"] and row["rank"] <= RANK_LIMIT else 0.0
                   for row in result])
    metrics = dict(mrr_at_25=float(rr.mean()), exact_at_25=int(np.count_nonzero(rr)),
                   exact_at_1=sum(row["rank"] == 1 for row in result),
                   exact_generated=sum(row["rank"] is not None for row in result),
                   draws=sum(row["draws"] for row in result))
    return metrics, rr


def select_full_cohort(split, count, rng, excluded=()):
    """Sample distinct compounds over the entire split before reading the spectra."""
    labels = rows_at(split, np.arange(len(split)), [KEY, LABEL, "molecular_formula"])
    selected = {}
    seen = set(excluded)
    for position in rng.permutation(len(labels)):
        row = labels[position]
        if row[KEY] in seen:
            continue
        key = connectivity_key(row[LABEL])
        if not key or key in seen:
            continue
        selected[int(position)] = key
        seen.update((key, row[KEY]))
        if len(selected) == count:
            break
    ordered = sorted(selected)
    measured = rows_at(split, ordered, list(MEASUREMENTS))
    by_position = dict(zip(ordered, measured, strict=True))
    return [(position, {**labels[position], **by_position[position]}, key)
            for position, key in selected.items()]


def run(args):
    def status(stage, **extra):
        print(stage, extra, flush=True)
        write_json(args.output / "status.json", dict(stage=stage, pid=os.getpid(), **extra))

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(SEED + int(args.smoke))
    fit_count, cal_count, test_count = (64, 32, 12) if args.smoke else (1200, 600, 1000)
    status("selecting_cohorts")
    data = sources()
    if args.smoke:
        validation = cohort(data["validation"], fit_count + cal_count, rng, unique=True)
        held = cohort(data["test"], test_count, rng, unique=True)
    else:
        validation = select_full_cohort(data["validation"], fit_count + cal_count, rng)
        if len(validation) < fit_count + cal_count:
            fit_count = len(validation) * 2 // 3
            cal_count = len(validation) - fit_count
        validation_keys = {value for _, row, key in validation for value in (row[KEY], key) if value}
        held = select_full_cohort(data["test"], test_count, rng, validation_keys)
        if not cal_count or not fit_count or len(held) != test_count:
            raise ValueError(f"Insufficient distinct compounds: fit={fit_count}, "
                             f"calibration={cal_count}, test={len(held)}")
    chosen = validation + held
    positions, readings, keys = zip(*chosen, strict=True)
    held_ids = data["test"].data["source_rows"][list(positions[len(validation):])].copy()
    if len(set(keys)) != len(keys):
        raise ValueError("Gate fitting, calibration and test must have distinct connectivity keys")
    excluded = set(keys) | {row[KEY] for row in readings}

    status("encoding", molecules=len(chosen), fit=fit_count, calibration=cal_count, test=test_count)
    mist, threshold = load_model()
    mist.eval()
    val_p, val_y = predictions(mist, data["validation"], np.asarray(positions[:len(validation)]))
    test_p, test_y = predictions(mist, data["test"], np.asarray(positions[len(validation):]))
    prob, truth = np.concatenate((val_p, test_p)), np.concatenate((val_y, test_y))
    del mist, data
    torch.cuda.empty_cache()

    status("ranking_formulas")
    buddy = annotate(readings, args.buddy_data)
    ordered = sorted((formula_mass(formula), formula) for formula in args.formula_counts)
    catalogue = args.formula_counts, np.array([item[0] for item in ordered]), [item[1] for item in ordered]
    formulas = []
    for reading, entry in zip(readings, buddy, strict=True):
        result = infer_buddy_formulas([reading], [entry], catalogue, FORMULA_COUNT, FORMULA_COUNT)
        formulas.append([item["formula"] for item in result["formula_candidates"] if supports_formula(item["formula"])])
    status("reading_structure_catalogs")
    catalog, catalog_counts = read_catalogs(args.catalog_dir, {f for group in formulas for f in group}, excluded)

    status("indexing_spectral_libraries", massbank=str(args.massbank) if args.massbank else None)
    massbank = list(islice(massbank_references(args.massbank, excluded), 1500 if args.smoke else None))
    if args.massbank and not massbank:
        raise ValueError("The supplied MassBank archive had no usable spectra")
    print(f"Accepted {len(massbank):,} MassBank references. Indexing GNPS", flush=True)
    library = ReferenceLibrary(args.gnps, excluded, workers=args.workers, additional=massbank,
                               record_limit=12000 if args.smoke else None)
    status("collecting_bit_evidence", references=len(library.references), massbank_references=len(massbank))
    base_by_molecule = prob > threshold
    prompt_molecules, prompt_formulas, matrix = [], [], [[], []]
    counts = Counter()
    for i, (reading, key, hypotheses) in enumerate(zip(readings, keys, formulas, strict=True)):
        spectral = spectral_evidence(library, reading, key)
        counts["spectra_with_fragment_bits"] += int(spectral[0].any())
        counts["molecules_with_catalog_candidates"] += int(any(formula in catalog for formula in hypotheses))
        for formula in hypotheses:
            prompt_id = len(prompt_molecules)
            prompt_molecules.append(i)
            prompt_formulas.append(formula)
            structure = catalog_evidence(prob[i], catalog.get(formula))
            for variant, rows in enumerate(matrix):
                bits, features = feature_rows(prob[i], base_by_molecule[i], structure, spectral, bool(variant))
                if bits.size:
                    rows.append((features, np.full(bits.size, prompt_id), bits))
        if (i + 1) % 100 == 0:
            print(f"Collected bit evidence for {i + 1}/{len(readings)} molecules", flush=True)
    del library, massbank

    status("fitting_and_calibrating_gates", fit=fit_count, calibration=cal_count)
    prompt_molecules = np.asarray(prompt_molecules, dtype=int)
    base = base_by_molecule[prompt_molecules]
    selected = prompt_molecules >= len(validation)
    held_molecules = prompt_molecules[selected]
    if not selected.any():
        raise ValueError("No held-out molecules had usable formula hypotheses")
    targets = truth[held_molecules]
    fingerprints = {ARMS[0]: base[selected]}
    report = dict(
        status="running", molecules=dict(fit=fit_count, calibration=cal_count, test=test_count),
        encoder="frozen CASMI Fragment MIST", mist_threshold=threshold,
        formula_source="BUDDY with formula-catalog fallback", catalog_counts=catalog_counts,
        spectra=dict(counts, gnps_references=str(args.gnps), massbank=str(args.massbank) if args.massbank else None),
        true_formula_prompted=sum(canonical_formula(readings[i]["molecular_formula"]) in formulas[i]
                                  for i in range(len(validation), len(chosen))),
        fingerprint_metrics={ARMS[0]: bit_counts(base[selected], targets)}, gates={}, decoder={})
    for name, rows in zip(ARMS[1:], matrix, strict=True):
        if rows:
            x, ids, columns = (np.concatenate(parts) for parts in zip(*rows, strict=True))
            locks, details = gate(x, ids, columns, prompt_molecules[ids], base, truth,
                                  (fit_count, len(validation)))
        else:
            locks, details = np.zeros_like(base), dict(cutoff=None, reason="no library-supported candidates")
        held_locks = locks[selected]
        added, wrong = int((held_locks & targets).sum()), int((held_locks & ~targets).sum())
        fingerprints[name] = base[selected] | held_locks
        report["gates"][name] = dict(details, correct_locks=added, incorrect_locks=wrong,
                                     molecules_with_locks=int(np.unique(held_molecules[held_locks.any(1)]).size))
        report["fingerprint_metrics"][name] = bit_counts(fingerprints[name], targets)
    del matrix
    write_json(args.output / "summary.json", report)

    status("decoding", molecules=test_count)
    meta = [dict(key=key, formulas=formulas[i], truth_formula=canonical_formula(reading["molecular_formula"]))
            for i, (_, reading, key) in enumerate(chosen) if i >= len(validation)]
    groups = defaultdict(list)
    for i, (molecule, formula) in enumerate(zip(held_molecules, np.asarray(prompt_formulas)[selected], strict=True)):
        groups[molecule - len(validation)].append((formula, i))
    prompts = []
    for i, group in sorted(groups.items()):
        for slot in range(FORMULA_COUNT):
            formula, prompt_id = group[slot % len(group)]
            prompts.extend((i, formula, prompt_id) for _ in range(NEIGHBORS))
    decoder = MSGPTDecoder("cuda", args.decoder)
    decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=8, prefix_attention=True)
    results = {}
    for name, bits in fingerprints.items():
        status("decoding", arm=name, prompts=len(prompts))
        # Identical fingerprints, formulas, prompt order and seeds have the same draws.
        identical = next((previous for previous in results if np.array_equal(bits, fingerprints[previous])), None)
        result = results[identical] if identical else decode_arm(decoder, f"bit_locks_{name}", bits, prompts, meta)
        results[name] = result
        metrics, rr = decode_summary(result)
        if name == ARMS[0]:
            baseline = rr
            bootstrap = np.random.default_rng(SEED).integers(0, test_count, (4000, test_count))
        delta = rr - baseline
        metrics.update(mrr_delta=float(delta.mean()), paired_ci_95=np.quantile(
            delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(), identical_to=identical)
        report["decoder"][name] = metrics
        write_json(args.output / "summary.json", report)
        print(name, metrics, flush=True)
    write_json(args.output / "molecules.json", [
        dict(row, source_row=int(source), **{name: results[name][i] for name in ARMS})
        for i, (row, source) in enumerate(zip(meta, held_ids, strict=True))
    ])
    report["status"] = "complete"
    write_json(args.output / "summary.json", report)
    status("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--catalog-dir", type=Path, default=CATALOGS)
    parser.add_argument("--gnps", type=Path, default=ROOT / "gnps-library.json")
    parser.add_argument("--massbank", type=Path)
    parser.add_argument("--buddy-data", type=Path, default=MODELS)
    parser.add_argument("--decoder", type=Path, default=MODELS / "msgpt_reduce_33.pt")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    index = json.loads((args.catalog_dir / "formula_index.json").read_text(encoding="utf-8"))
    args.formula_counts = Counter()
    for counts in index["formulas"].values():
        args.formula_counts.update(counts)
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output / "experiment.lock"):
        try:
            run(args)
        except Exception as error:
            write_json(args.output / "status.json", dict(stage="failed", pid=os.getpid(), error=str(error)))
            raise


if __name__ == "__main__":
    main()

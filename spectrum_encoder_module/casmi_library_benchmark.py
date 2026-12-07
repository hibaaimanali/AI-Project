"""Compare library-first CASMI ranking on the saved 5,000-spectrum holdout.

Run the formula and baseline stages first, compare to export formula scores,
and decode to compare structure scores using the existing MIST and MS-GPT outputs.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pyarrow.compute as pc
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
import torch

from SMILES_decoder_module.fingerprint import MORGAN
from .casmi_formula import (ADDUCT_MASS, PROTON, _fragment_score, _fragments, atom_mass,
                            format_formula, formula_catalogue, infer_formulas, parse_formula)
from .casmi_library import spectral_matches
from .casmi_scoring import connectivity_key
from .casmi_submission import _decode, _insert_prompts, _rank, _sha, _state
from .data import PEAK_COLUMNS
from .finetune_data import _project_rows, write_json
from .full_pipeline import _load_decoder


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "spectrum_encoder_module" / "artifacts"
DATA = ROOT / "enveda-CASMI26-molecule-id-mass-spectra" / "train.parquet"
SPLITS = ARTIFACTS / "mist_distill_expand" / "splits"
CACHE = ARTIFACTS / "mist_dreams_6h"
OUTPUT = ARTIFACTS / "casmi_library_first_5000"
MEASUREMENTS = ("precursor_mz", "adduct", "ionization_mode", *PEAK_COLUMNS)
ENCODERS = ("mist", "dreams", "recursive_mist")
PPM = 20
FORMULA_LIMIT = 8
DECODER_FORMULAS = 3
BITS = np.bitwise_count(np.arange(256, dtype=np.uint8))
WATER = 2 * atom_mass("H") + atom_mass("O")
SODIUM = ADDUCT_MASS["[M+Na]+"]
AMMONIUM = ADDUCT_MASS["[M+NH4]+"]
ELECTRON = atom_mass("H") - PROTON
EXTRA_ADDUCTS = {
    "[2M+H]+": (2, 1, PROTON), "[2M-H]-": (2, 1, -PROTON),
    "[2M+Na]+": (2, 1, SODIUM), "[2M+NH4]+": (2, 1, AMMONIUM),
    "[2M+Na-2H]-": (2, 1, SODIUM - 2 * PROTON), "[M+2H]2+": (1, 2, 2 * PROTON),
    "[2M+Ca]2+": (2, 2, atom_mass("Ca") - 2 * ELECTRON),
    "[M-H2O+H]+": (1, 1, PROTON - WATER), "[M-2H2O+H]+": (1, 1, PROTON - 2 * WATER),
    "[M-H2O-H]-": (1, 1, -PROTON - WATER), "[M]+": (1, 1, -ELECTRON),
    "[M+C2H4O2-H]-": (1, 1, 2 * atom_mass("C") + 4 * atom_mass("H") + 2 * atom_mass("O") - PROTON),
}


def inputs():
    split = json.loads((SPLITS / "split.json").read_text())
    stat = DATA.stat()
    if (stat.st_size, stat.st_mtime_ns) != (split["bytes"], split["modified_ns"]):
        raise ValueError("Saved split belongs to another parquet")
    train = np.load(SPLITS / "train_rows.npy", allow_pickle=False)
    test = np.load(SPLITS / "test_rows.npy", allow_pickle=False)
    if len(test) != 5000 or np.intersect1d(train, test).size:
        raise ValueError("Expected 5,000 disjoint held-out spectra")
    rows = [row for table in _project_rows(DATA, test, [*MEASUREMENTS, "molecular_formula", "normalized_smiles", "inchikey14"])
            for row in table.to_pylist()]
    if len(rows) != len(test) or len({row["inchikey14"] for row in rows}) != len(test):
        raise ValueError("Expected one spectrum per held-out molecule")
    fingerprints = []
    for name in ENCODERS:
        with np.load(CACHE / name / "fingerprints.npz", allow_pickle=False) as file:
            if not np.array_equal(file["source_rows"], test) or file["packed"].shape != (len(test), 512):
                raise ValueError(f"Invalid saved predictions for {name}")
            fingerprints.append(file["packed"])
    return train, test, rows, np.stack(fingerprints, axis=1)


def measure(row):
    precursor, adduct = row["precursor_mz"], row["adduct"]
    if precursor is None or not np.isfinite(precursor) or precursor <= 2:
        return None, False
    proton = -PROTON if row["ionization_mode"] == "negative" or (adduct or "").endswith("-") else PROTON
    molecules, charge, shift = EXTRA_ADDUCTS.get(adduct, (1, 1, ADDUCT_MASS.get(adduct, proton)))
    neutral = (charge * precursor - shift) / molecules
    return (neutral if neutral > 0 else None), adduct in ADDUCT_MASS or adduct in EXTRA_ADDUCTS


def build_structures(train, held_keys, catalogue):
    frequencies = catalogue[0]
    groups = defaultdict(list)
    by_smiles = {}
    seen = set()
    with rdBase.BlockLogs():
        for table in _project_rows(DATA, train, ["molecular_formula", "normalized_smiles", "inchikey14"]):
            for row in pc.unique(table["inchikey14"]).to_pylist():
                if row in held_keys:
                    raise ValueError(f"Training library contains a held-out connectivity key: {row}")
            for row in table.to_pylist():
                key, smiles, label = row["inchikey14"], row["normalized_smiles"], row["molecular_formula"]
                if not key or not smiles or (key, label) in seen:
                    continue
                seen.add((key, label))
                counts = parse_formula(label)
                formula = format_formula(counts) if counts else None
                if formula not in frequencies:
                    continue
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    continue
                Chem.RemoveStereochemistry(molecule)
                groups[formula].append(np.packbits(MORGAN.GetFingerprintAsNumPy(molecule)))
                by_smiles[smiles] = formula
    return {formula: np.stack(values) for formula, values in groups.items()}, by_smiles


def predict_agreement(query, references):
    if references is None:
        return np.zeros(len(query))
    intersection = BITS[query[:, None, :] & references].sum(axis=-1)
    union = BITS[query[:, None, :] | references].sum(axis=-1)
    return (intersection / union.clip(min=1)).max(axis=-1)


def candidates(row, query, catalogue, structures, spectral):
    frequencies, masses, formula_names = catalogue
    mass, known = measure(row)
    if mass is None:
        return mass, known, []
    tolerance = mass * PPM * 1e-6
    lo = int(np.searchsorted(masses, mass - tolerance))
    hi = int(np.searchsorted(masses, mass + tolerance, side="right"))
    peaks = _fragments([row])
    result = []
    for i in range(lo, hi):
        formula = formula_names[i]
        ppm = abs(float(masses[i]) - mass) / mass * 1e6
        fragment = _fragment_score(formula, peaks)
        prior = math.log1p(min(5000, frequencies[formula])) / math.log1p(5000)
        physics = 0.46 * math.exp(-ppm / 12) + 0.42 * fragment + 0.12 * prior
        cosine = spectral.get(formula, 0.0)
        similarity = predict_agreement(query, structures.get(formula))
        result.append({"formula": formula, "mass_error_ppm": ppm, "peak_support": fragment,
                       "spectral_cosine": cosine, "fingerprint_scores": similarity.tolist(),
                       "physics": physics, "score": 0.65 * physics + 0.25 * float(similarity.mean()) + 0.10 * cosine})
    return mass, known, result


def hybrid(ranked, baseline, limit):
    # Reserve up to a quarter of the decoder budget for formulas from baseline inference.
    reserve = max(1, limit // 4)
    result = list(ranked[:limit - reserve])
    included = {item["formula"] for item in result}
    for item in (*baseline, *ranked):
        if len(result) == limit:
            break
        if item["formula"] not in included:
            result.append(item)
            included.add(item["formula"])
    return result


def rank_of(items, truth):
    return next((i for i, item in enumerate(items, 1) if item["formula"] == truth), None)


def metrics(ranks, cutoffs):
    return {f"top_{k}": {"hits": sum(rank is not None and rank <= k for rank in ranks),
                         "rate": sum(rank is not None and rank <= k for rank in ranks) / len(ranks)}
            for k in cutoffs} | {"mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks)}


def formula_stage(output, rebuild):
    train, test, rows, fingerprints = inputs()
    saved = json.loads((CACHE / "formula_hypotheses.json").read_text())
    if saved["source_rows"] != test.tolist() or saved["formula_limit"] != DECODER_FORMULAS:
        raise ValueError("Cached baseline hypotheses are for another split or decoder budget")
    queries = [{name: row[name] for name in MEASUREMENTS} for row in rows]
    catalogue = formula_catalogue(DATA, row_indices=train)
    print(f"Indexed {len(catalogue[0]):,} training formulas", flush=True)
    baseline_path = output / "baseline_top_eight.json"
    if rebuild:
        with ProcessPoolExecutor(max_workers=4, initializer=initialize_inference, initargs=(catalogue,)) as pool:
            expanded = list(pool.map(infer_eight, queries, chunksize=16))
        write_json(baseline_path, {"source_rows": test.tolist(), "hypotheses": expanded})
        return
    fingerprint_lookup, by_smiles = build_structures(train, {row["inchikey14"] for row in rows}, catalogue)
    print(f"Indexed {sum(map(len, fingerprint_lookup.values())):,} training structures", flush=True)
    print("Searching training spectra for fragment matches", flush=True)
    matches = spectral_matches(DATA, {i: [row] for i, row in enumerate(queries)}, row_indices=train)
    print(f"Spectral evidence available for {len(matches):,} queries", flush=True)
    ranks = defaultdict(list)
    output_rows = []
    unseen = Counter()
    for index, (source_row, row, query, baseline) in enumerate(zip(test, rows, fingerprints, saved["hypotheses"], strict=True)):
        spectral = defaultdict(float)
        for _, cosine, _, smiles in matches.get(index, ()):
            mol = None if smiles in by_smiles else Chem.MolFromSmiles(smiles)
            formula = by_smiles.get(smiles) if mol is None else rdkit_formula(mol)
            if formula:
                spectral[formula] = max(spectral[formula], cosine)
        mass, known_adduct, retrieved = candidates(row, query, catalogue, fingerprint_lookup, spectral)
        ordered = sorted(retrieved, key=lambda item: (-item["score"], item["formula"]))
        base = baseline["formula_candidates"]
        mixed = hybrid(ordered, base, FORMULA_LIMIT)
        decoder_mixed = hybrid(ordered, base, DECODER_FORMULAS)
        label = parse_formula(row["molecular_formula"])
        truth = format_formula(label) if label else row["molecular_formula"]
        if rank_of(retrieved, truth) is None:
            unseen["missing_formula_label" if not truth else "absent_from_training_catalogue" if truth not in catalogue[0]
                   else "outside_mass_window_or_missing_precursor"] += 1
        arms = {"current_baseline_3": base, "library_mass": sorted(retrieved, key=lambda item: item["mass_error_ppm"]),
                "library_mass_fragments": sorted(retrieved, key=lambda item: (-item["physics"], item["formula"])),
                "library_mass_fragments_spectral": sorted(retrieved, key=lambda item: -(0.90 * item["physics"] + 0.10 * item["spectral_cosine"])),
                "library_all_encoders": ordered, "hybrid_8": mixed, "hybrid_3": decoder_mixed}
        for j, name in enumerate(ENCODERS):
            arms[f"library_{name}"] = sorted(retrieved, key=lambda item: -(0.65 * item["physics"] +
                                               0.25 * item["fingerprint_scores"][j] + 0.10 * item["spectral_cosine"]))
        row_ranks = {name: rank_of(items, truth) for name, items in arms.items()}
        for name, rank in row_ranks.items():
            ranks[name].append(rank)
        output_rows.append({"source_row": int(source_row), "formula": truth, "molecule_key": row["inchikey14"],
                            "adduct": row["adduct"], "known_adduct": known_adduct, "neutral_mass": mass,
                            "candidate_count": len(retrieved), "ranks": row_ranks, "hybrid_8": mixed,
                            "hybrid_3": decoder_mixed})
        if (index + 1) % 1000 == 0:
            print(f"Ranked {index + 1:,}/{len(test):,} spectra", flush=True)
    write_json(output / "formula_rankings.json", output_rows)
    report = {"spectra": len(test), "train_spectra": len(train), "selection_seed": 42, "mass_window_ppm": PPM,
              "retrieval": {"correct_formula": len(rows) - sum(unseen.values()), "misses": dict(unseen),
                            "any_candidate": sum(item["candidate_count"] > 0 for item in output_rows),
                            "mean_candidates": sum(item["candidate_count"] for item in output_rows) / len(rows),
                            "spectral_match_queries": len(matches)},
              "formula_ranking": {name: metrics(values, (1, 3) if name.endswith("_3") else (1, 3, 8))
                                  for name, values in ranks.items()}}
    write_json(output / "formula_scores.json", report)
    print(json.dumps(report, indent=2), flush=True)


def rdkit_formula(molecule):
    label = parse_formula(rdMolDescriptors.CalcMolFormula(molecule))
    return format_formula(label) if label else None


def initialize_inference(catalogue):
    global BASELINE_CATALOGUE
    BASELINE_CATALOGUE = catalogue


def infer_eight(row):
    return infer_formulas([row], BASELINE_CATALOGUE, FORMULA_LIMIT)


def expanded_scores(output):
    saved = json.loads((output / "baseline_top_eight.json").read_text())
    rows = json.loads((output / "formula_rankings.json").read_text())
    if saved["source_rows"] != [row["source_row"] for row in rows]:
        raise ValueError("Expanded baseline has different holdout rows")
    path = output / "formula_scores.json"
    report = json.loads(path.read_text())
    baseline_ranks, hybrid_ranks = [], []
    stratified = defaultdict(lambda: defaultdict(list))
    with (output / "formula_ranks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_row", "molecule_key", "reference_formula", "library_candidates", "baseline_rank",
                         "hybrid_rank", "hybrid_top_formulas"])
        for item, row in zip(saved["hypotheses"], rows, strict=True):
            baseline = item["formula_candidates"]
            library_count = min(row["candidate_count"], FORMULA_LIMIT - FORMULA_LIMIT // 4)
            mixture = hybrid(row["hybrid_8"][:library_count], baseline, FORMULA_LIMIT)
            baseline_rank = rank_of(baseline, row["formula"])
            hybrid_rank = rank_of(mixture, row["formula"])
            baseline_ranks.append(baseline_rank)
            hybrid_ranks.append(hybrid_rank)
            group = "existing_adducts" if row["adduct"] in ADDUCT_MASS else "other_adducts"
            stratified[group]["current_baseline_8"].append(baseline_rank)
            stratified[group]["hybrid_8"].append(hybrid_rank)
            writer.writerow([row["source_row"], row["molecule_key"], row["formula"], row["candidate_count"],
                             baseline_rank, hybrid_rank, " ".join(candidate["formula"] for candidate in mixture)])
    report["formula_ranking"]["current_baseline_8"] = metrics(baseline_ranks, (1, 3, 8))
    report["formula_ranking"]["hybrid_8"] = metrics(hybrid_ranks, (1, 3, 8))
    report["by_adduct_support"] = {group: {name: metrics(ranks, (1, 3, 8)) for name, ranks in arms.items()}
                                   for group, arms in stratified.items()}
    write_json(path, report)
    print(json.dumps(report["formula_ranking"]["current_baseline_8"], indent=2), flush=True)


def decode_stage(output, batch_size, generation):
    _, test, rows, fingerprints = inputs()
    ranking_file = output / "formula_rankings.json"
    rankings = json.loads(ranking_file.read_text())
    baseline_file = CACHE / "formula_hypotheses.json"
    baseline = json.loads(baseline_file.read_text())
    if baseline["source_rows"] != test.tolist() or [row["source_row"] for row in rankings] != test.tolist():
        raise ValueError("Structure comparison inputs belong to different holdouts")
    settings = SimpleNamespace(batch_size=batch_size, samples=16, seed=42, workers=4)
    packed = fingerprints[:, 0, :]
    cache_uri = (CACHE / "mist" / "decoder.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(cache_uri, uri=True)) as saved, closing(sqlite3.connect(output / "decoder.sqlite")) as conn:
        cache_config = json.loads(saved.execute("SELECT config FROM settings").fetchone()[0])
        if (cache_config["formulas"] != _sha(baseline_file) or cache_config["samples"] != settings.samples
                or cache_config["seed"] != settings.seed
                or cache_config["fingerprints"] != _sha(CACHE / "mist" / "fingerprints.npz")):
            raise ValueError("Existing MS-GPT outputs use different prompts or sampling settings")
        with conn:
            _state(conn, {"rankings": _sha(ranking_file), "baseline": _sha(baseline_file), **vars(settings)})
            for index, (bits, row) in enumerate(zip(packed, rankings, strict=True)):
                _insert_prompts(conn, index, [item["formula"] for item in row["hybrid_3"]], [bits.tobytes()])
            conn.executemany("UPDATE decoder_inputs SET candidates=? WHERE formula=? AND fingerprint=? AND candidates IS NULL",
                             saved.execute("SELECT candidates, formula, fingerprint FROM decoder_inputs WHERE candidates IS NOT NULL"))
        total, done = conn.execute("SELECT COUNT(*), COUNT(candidates) FROM decoder_inputs").fetchone()
        baseline_prompts = set(saved.execute("SELECT formula, fingerprint FROM decoder_inputs WHERE candidates IS NOT NULL"))
        reused = sum(prompt in baseline_prompts for prompt in conn.execute("SELECT formula, fingerprint FROM decoder_inputs"))
        print(f"MS-GPT hybrid: {done:,}/{total:,} prompts already decoded, {reused:,} shared with baseline", flush=True)
        if done < total:
            torch.set_num_threads(4)
            decoder = _load_decoder({"device": "cuda", "compile_backend": "eager", "generation": generation}, batch_size)
            _decode(conn, settings, decoder)
        with ProcessPoolExecutor(max_workers=4) as pool:
            references = list(pool.map(connectivity_key, (row["normalized_smiles"] for row in rows), chunksize=32))
        if not all(references):
            raise ValueError("Missing a held-out reference structure")
        arm_ranks = defaultdict(list)
        with (output / "structure_ranks.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["source_row", "baseline_rank", "hybrid_rank"])
            for index, (bits, row, base, reference) in enumerate(zip(packed, rankings, baseline["hypotheses"], references, strict=True)):
                hybrid_item = {"neutral_mass": row["neutral_mass"], "formula_candidates": row["hybrid_3"]}
                for name, database, item in (("baseline", saved, base), ("hybrid", conn, hybrid_item)):
                    candidates = _rank(database, index, bits[None, :], item, (), (), use_cached_competition_keys=True)
                    rank = next((i for i, candidate in enumerate(candidates, 1) if candidate["key"] == reference), None)
                    arm_ranks[name].append(rank)
                writer.writerow([row["source_row"], arm_ranks["baseline"][-1], arm_ranks["hybrid"][-1]])
                if (index + 1) % 1000 == 0:
                    stream.flush()
                    print(f"Scored structures for {index + 1:,}/{len(rows):,} spectra", flush=True)
    report = {"spectra": len(rows), "fingerprint_encoder": "mist", "max_formulas_per_spectrum": DECODER_FORMULAS,
              "samples_per_prompt": settings.samples, "unique_hybrid_prompts": total,
              "prompts_reused_from_baseline": reused, "arms": {name: metrics(values, (1, 5, 25)) for name, values in arm_ranks.items()}}
    write_json(output / "structure_scores.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("formula", "baseline", "compare", "decode"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--generation", choices=("cuda_graph_prefix", "cached"), default="cuda_graph_prefix")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "compare":
        expanded_scores(args.output)
    elif args.stage == "decode":
        decode_stage(args.output, args.batch_size, args.generation)
    else:
        formula_stage(args.output, rebuild=args.stage == "baseline")


if __name__ == "__main__":
    main()

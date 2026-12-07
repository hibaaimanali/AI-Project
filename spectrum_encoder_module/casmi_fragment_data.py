"""Prepare mass-constrained candidates and weak fragment labels for CASMI MIST."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import json

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator

from SMILES_decoder_module.fingerprint import MORGAN
from .artifacts.kaggle_mist_smoke.rehearse_data import encode
from .casmi_formula import (ADDUCT_MASS, EXPLICIT, PROTON, _fragment_score, _fragments, atom_mass,
                            enumerate_formulas, format_formula, formula_catalogue, formula_mass, parse_formula)
from .casmi_library_benchmark import CACHE, DATA, MEASUREMENTS, SPLITS, measure
from .finetune_data import LABEL, _project_rows, write_json
from .native_mist_data import identity


ELEMENTS = ("C", "H", *EXPLICIT)
ELEMENT_SET = set(ELEMENTS)
MASSES = np.array([atom_mass(element) for element in ELEMENTS])
HYDROGEN = ELEMENTS.index("H")
MAX_ELEMENT_COUNT = np.iinfo(np.int16).max
PEAK_TARGETS = 20
CANDIDATES = 256
TRAIN_CANDIDATES = 24
PPM = 20
SEED = 825


@lru_cache(maxsize=65536)
def canonical_formula(formula):
    counts = parse_formula(formula)
    return format_formula(counts) if counts else formula


@lru_cache(maxsize=65536)
def element_counts(formula):
    counts = parse_formula(formula)
    if counts is None or not counts.keys() <= ELEMENT_SET or max(counts.values()) > MAX_ELEMENT_COUNT:
        return None
    return np.array([counts[element] for element in ELEMENTS], dtype=np.int16)


def fragment_components(mol):
    bonds = [bond.GetIdx() for bond in mol.GetBonds() if not bond.IsInRing()]
    pairs = list(combinations(bonds, 2))
    if len(pairs) > 16:
        pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 16, dtype=int)]
    components = set()
    for cut in (*((bond,) for bond in bonds), *pairs):
        broken = Chem.FragmentOnBonds(mol, list(cut), addDummies=False)
        components.update(map(frozenset, Chem.GetMolFrags(broken)))
    return components


@lru_cache(maxsize=1024)
def fragment_bank(smiles, formula):
    parent = element_counts(formula)
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if parent is None or mol is None or not mol.GetNumAtoms():
        return None
    Chem.RemoveStereochemistry(mol)
    atoms = np.zeros((mol.GetNumAtoms(), len(ELEMENTS)), dtype=np.int16)
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in ELEMENT_SET:
            return None
        atoms[atom.GetIdx(), ELEMENTS.index(symbol)] = 1
        atoms[atom.GetIdx(), HYDROGEN] += atom.GetTotalNumHs()

    additional = rdFingerprintGenerator.AdditionalOutput()
    additional.AllocateBitInfoMap()
    MORGAN.GetFingerprint(mol, additionalOutput=additional)
    environments = []
    for bit, sites in additional.GetBitInfoMap().items():
        for center, radius in sites:
            environment = {center}
            for index in Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center) if radius else ():
                bond = mol.GetBondWithIdx(index)
                environment.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            environments.append((bit, environment))

    vectors, fingerprints = [], []
    for component in sorted(fragment_components(mol), key=lambda atoms: tuple(sorted(atoms))):
        if len(component) < 2 or len(component) == len(atoms):
            continue
        counts = atoms[list(component)].sum(axis=0)
        bits = np.zeros(4096, dtype=np.uint8)
        for bit, environment in environments:
            if environment <= component:
                bits[bit] = 1
        packed = np.packbits(bits)
        for hydrogen_shift in (-2, -1, 0, 1, 2):
            variant = counts.copy()
            variant[HYDROGEN] += hydrogen_shift
            if 0 <= variant[HYDROGEN] and (variant <= parent).all():
                vectors.append(variant)
                fingerprints.append(packed)
    if not vectors:
        return None
    vectors = np.asarray(vectors, dtype=np.int16)
    return vectors @ MASSES, vectors, np.stack(fingerprints)


def fragment_labels(row, spectrum, formula):
    valid = np.zeros(PEAK_TARGETS, dtype=bool)
    counts = np.zeros((PEAK_TARGETS, len(ELEMENTS)), dtype=np.float16)
    common = np.zeros((PEAK_TARGETS, 512), dtype=np.uint8)
    possible = np.zeros_like(common)
    bank = fragment_bank(row[LABEL], formula)
    if bank is None:
        return valid, counts, common, possible
    masses, formulas, fingerprints = bank
    adduct = row["adduct"]
    proton = -PROTON if row["ionization_mode"] == "negative" or (adduct or "").endswith("-") else PROTON
    shifts = np.array(sorted({proton, ADDUCT_MASS.get(adduct, proton)}))
    for i, mz in enumerate(spectrum["mz"][:min(spectrum["length"], PEAK_TARGETS)]):
        if mz < 45 or (row["precursor_mz"] and mz >= row["precursor_mz"] - 0.5):
            continue
        error = np.abs(masses[:, None] + shifts - mz).min(axis=1)
        matches = error <= max(0.004, mz * PPM * 1e-6)
        if not matches.any():
            continue
        valid[i] = True
        counts[i] = np.unique(formulas[matches], axis=0).mean(axis=0)
        common[i] = np.bitwise_and.reduce(fingerprints[matches], axis=0)
        possible[i] = np.bitwise_or.reduce(fingerprints[matches], axis=0)
    return valid, counts, common, possible


@lru_cache(maxsize=256)
def mass_candidates(mass):
    formulas = {formula for formula in enumerate_formulas(mass, PPM) if element_counts(formula) is not None}
    return formulas, sorted(formulas, key=lambda formula: (abs(formula_mass(formula) - mass), formula))[:CANDIDATES]


def formula_candidates(row, truth, training):
    mass, _ = measure(row)
    limit = TRAIN_CANDIDATES if training else CANDIDATES
    counts = np.zeros((limit, len(ELEMENTS)), dtype=np.int16)
    features = np.zeros((limit, 2), dtype=np.float32)
    mask = np.zeros(limit, dtype=bool)
    if mass is None:
        return counts, features, mask, -1, False, 0
    formulas, ordered = mass_candidates(mass)
    hits = truth in formulas
    shortlist = ordered[:limit]
    if training and hits and truth not in shortlist:
        shortlist[-1] = truth
    peaks = _fragments([row])
    for i, formula in enumerate(shortlist):
        counts[i] = element_counts(formula)
        ppm = abs(formula_mass(formula) - mass) / mass * 1e6
        features[i] = ppm / PPM, _fragment_score(formula, peaks)
        mask[i] = True
    label = shortlist.index(truth) if truth in shortlist else -1
    return counts, features, mask, label, hits, len(formulas)


def prepare_chunk(task):
    rows, training = task
    spectra = encode(rows)
    candidates, fragment_targets = [], []
    for row, spectrum in zip(rows, spectra, strict=True):
        formula = canonical_formula(row["molecular_formula"])
        candidates.append(formula_candidates(row, formula, training))
        if training:
            fragment_targets.append(fragment_labels(row, spectrum, formula))
    # Hide outlier precursor measurements with no representable candidates from the raw peak encoder.
    precursors = [row["precursor_mz"] or 0 for row in rows]
    precursors = [0 if mz > MAX_ELEMENT_COUNT and candidate[-1] == 0 else mz
                  for mz, candidate in zip(precursors, candidates, strict=True)]
    result = dict(spectra=spectra, precursor=np.asarray(precursors, dtype=np.float32),
                  adduct=np.asarray([row["adduct"] or "" for row in rows]))
    for name, values in zip(("counts", "features", "mask", "label", "enumerated", "candidate_count"), zip(*candidates), strict=True):
        result[name] = np.stack(values)
    if training:
        for name, values in zip(("fragment_mask", "fragment_counts", "common", "possible"), zip(*fragment_targets), strict=True):
            result[name] = np.stack(values)
    return result


def partition(train_size, validation_size, smoke):
    train = np.load(SPLITS / "train_rows.npy", allow_pickle=False)
    valid = np.load(SPLITS / "validation_rows.npy", allow_pickle=False)
    holdout = np.load(SPLITS / "test_rows.npy", allow_pickle=False)
    source_formulas = pq.read_table(DATA, columns=["molecular_formula"])[0].to_pylist()
    catalogue = formula_catalogue(DATA, row_indices=train)[0]
    benchmark = json.loads((CACHE.parent / "casmi_library_first_5000" / "formula_scores.json").read_text())
    novel = np.asarray([i for i in holdout if canonical_formula(source_formulas[i]) not in catalogue])
    if len(novel) != benchmark["retrieval"]["misses"]["absent_from_training_catalogue"]:
        raise ValueError("Novel-formula holdout differs from the completed catalogue benchmark")
    rng = np.random.default_rng(SEED)
    test_formulas = set(canonical_formula(source_formulas[i]) for i in novel)
    validation_formulas = set()
    validation = []
    for i in rng.permutation(valid):
        formula = canonical_formula(source_formulas[i])
        if formula in test_formulas or formula in validation_formulas or element_counts(formula) is None:
            continue
        validation.append(i)
        validation_formulas.add(formula)
        if len(validation) == validation_size:
            break
    excluded = test_formulas | validation_formulas
    training = []
    for i in rng.permutation(train):
        formula = canonical_formula(source_formulas[i])
        if formula in excluded or element_counts(formula) is None:
            continue
        training.append(i)
        if len(training) == train_size:
            break
    if len(training) != train_size or len(validation) != validation_size:
        raise ValueError("Requested too many disjoint CASMI train or validation rows")
    if smoke:
        novel = rng.choice(novel, min(24, len(novel)), replace=False)
    return {"train": np.sort(training), "validation": np.sort(validation), "test": np.sort(novel)}


def prepare(output, train_size, validation_size, workers, smoke):
    directory = output / "data"
    directory.mkdir(exist_ok=True)
    manifest = directory / "split.json"
    settings = dict(source=identity(DATA), train_size=train_size, validation_size=validation_size, smoke=smoke,
                    candidates=CANDIDATES, train_candidates=TRAIN_CANDIDATES, ppm=PPM, seed=SEED)
    if manifest.exists():
        if json.loads(manifest.read_text())["settings"] != settings:
            raise ValueError("Prepared spectra belong to a different run configuration")
        return
    subsets = partition(train_size, validation_size, smoke)
    columns = [*MEASUREMENTS, LABEL, "molecular_formula"]
    summaries = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, indices in subsets.items():
            print(f"Preparing {name}: {len(indices):,} spectra", flush=True)
            tasks = ((batch.to_pylist(), name == "train") for table in _project_rows(DATA, indices, columns)
                     for batch in table.to_batches(max_chunksize=32))
            pieces, done, milestone = [], 0, 1000
            for chunk in pool.map(prepare_chunk, tasks, buffersize=2 * workers):
                pieces.append(chunk)
                done += len(chunk["spectra"])
                if done >= milestone:
                    print(f"Prepared {done:,}/{len(indices):,} {name} spectra", flush=True)
                    milestone += 1000
            if done != len(indices):
                raise ValueError(f"Prepared {done} of {len(indices)} {name} spectra")
            data = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
            with (directory / f"{name}.npz.tmp").open("wb") as stream:
                np.savez(stream, source_rows=indices, **data)
            (directory / f"{name}.npz.tmp").replace(directory / f"{name}.npz")
            summaries[name] = {"spectra": len(indices), "enumerated_hits": int(data["enumerated"].sum()),
                               "shortlist_hits": int((data["label"] >= 0).sum())}
            if name == "train":
                summaries[name]["spectra_with_fragment_labels"] = int(data["fragment_mask"].any(axis=1).sum())
                summaries[name]["labeled_peaks"] = int(data["fragment_mask"].sum())
            print(f"{name}: {summaries[name]}", flush=True)
    write_json(manifest, {"settings": settings, "splits": summaries})


def full_partition(smoke):
    limits = {"train": 64, "validation": 24, "test": 24}
    split = json.loads((SPLITS / "split.json").read_text())
    source = DATA.stat()
    if (source.st_size, source.st_mtime_ns) != (split["bytes"], split["modified_ns"]):
        raise ValueError("The saved split belongs to a different source parquet")
    subsets = {name: np.load(SPLITS / f"{name}_rows.npy", allow_pickle=False) for name in limits}
    for name, indices in subsets.items():
        if len(indices) != split[name] or np.any(np.diff(indices) <= 0):
            raise ValueError(f"Invalid normal {name} split")
    if len(np.unique(np.concatenate(list(subsets.values())))) != sum(map(len, subsets.values())):
        raise ValueError("The saved train, validation and test rows overlap")
    if smoke:
        rng = np.random.default_rng(SEED)
        subsets = {name: np.sort(rng.choice(indices, limits[name], replace=False)) for name, indices in subsets.items()}
    else:
        # Keep the same catalogue-miss score alongside the full standard test score.
        rows = json.loads((CACHE.parent / "casmi_library_first_5000" / "formula_rankings.json").read_text())
        catalogue = formula_catalogue(DATA, row_indices=subsets["train"])[0]
        if [row["source_row"] for row in rows] != subsets["test"].tolist():
            raise ValueError("The catalogue benchmark uses different test rows")
        subsets["catalogue_misses"] = np.array([row["source_row"] for row in rows if row["formula"] not in catalogue])
    return subsets


def cache_split(directory, indices, name, pool, workers, adducts):
    directory.mkdir(exist_ok=True)
    cursor_path = directory / "progress.json"
    summary = dict(spectra=0, enumerated_hits=0, shortlist_hits=0, spectra_with_fragment_labels=0, labeled_peaks=0)
    if cursor_path.exists():
        summary = json.loads(cursor_path.read_text())
    done = summary["spectra"]
    if done == len(indices):
        return summary
    arrays = {}
    training = name == "train"
    columns = [*MEASUREMENTS, LABEL, "molecular_formula"]
    tasks = ((batch.to_pylist(), training) for table in _project_rows(DATA, indices[done:], columns)
             for batch in table.to_batches(max_chunksize=64))
    next_save = done + 8192
    first_chunk = True
    print(f"Preparing {name}: {done:,}/{len(indices):,} spectra", flush=True)
    for chunk in pool.map(prepare_chunk, tasks, buffersize=2 * workers):
        end = done + len(chunk["spectra"])
        chunk["source_rows"] = indices[done:end]
        chunk["adduct"] = np.array([adducts.get(label, 0) for label in chunk["adduct"]], dtype=np.int16)
        if not arrays:
            mode = "r+" if done else "w+"
            for key, value in chunk.items():
                arrays[key] = np.lib.format.open_memmap(directory / f"{key}.npy", mode=mode, dtype=value.dtype,
                                                       shape=(len(indices), *value.shape[1:]))
        for key, value in chunk.items():
            arrays[key][done:end] = value
        summary["enumerated_hits"] += int(chunk["enumerated"].sum())
        summary["shortlist_hits"] += int((chunk["label"] >= 0).sum())
        if training:
            summary["spectra_with_fragment_labels"] += int(chunk["fragment_mask"].any(axis=1).sum())
            summary["labeled_peaks"] += int(chunk["fragment_mask"].sum())
        summary["spectra"] = done = end
        if first_chunk:
            print(f"Prepared first {done:,} {name} spectra", flush=True)
            first_chunk = False
        if done >= next_save or done == len(indices):
            for array in arrays.values():
                array.flush()
            write_json(cursor_path, summary)
            print(f"Prepared {name}: {done:,}/{len(indices):,} spectra", flush=True)
            next_save = done + 8192
    if done != len(indices):
        raise ValueError(f"Prepared only {done:,} of {len(indices):,} {name} spectra")
    return summary


def prepare_full(directory, workers, smoke, adducts):
    directory.mkdir(exist_ok=True)
    manifest = directory / "split.json"
    manifest_settings = dict(source=identity(DATA), split=identity(SPLITS / "split.json"), smoke=smoke,
                             candidates=CANDIDATES, train_candidates=TRAIN_CANDIDATES, ppm=PPM, seed=SEED)
    settings = directory / "settings.json"
    if settings.exists() and json.loads(settings.read_text()) != manifest_settings:
        raise ValueError("Prepared cache uses different full-split settings")
    if manifest.exists():
        return json.loads(manifest.read_text())["splits"]
    if not settings.exists():
        write_json(settings, manifest_settings)
    subsets = full_partition(smoke)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        summaries = {name: cache_split(directory / name, indices, name, pool, workers, adducts)
                     for name, indices in subsets.items() if name != "catalogue_misses"}
    if "catalogue_misses" in subsets:
        np.save(directory / "catalogue_misses.npy", subsets["catalogue_misses"], allow_pickle=False)
    write_json(manifest, {"settings": manifest_settings, "splits": summaries})
    return summaries

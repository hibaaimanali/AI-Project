"""Make a compound-held-out CASMI split and a compact MIST training cache."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from mist.utils import chem_utils

from SMILES_decoder_module.fingerprint import MORGAN, achiral_molecule
from .data import FORMULA_COLUMN, PEAK_COLUMNS, fingerprint_array
from .mist_encoder import MAX_MODEL_FRAGMENTS, SUPPORTED_ADDUCTS, spectrum_to_mist


SEED = 42
NEGATIVE = "[M-H]-"
LABEL = "normalized_smiles"
KEY = "inchikey14"
TRAIN_FRACTION = 0.40
TEST_SIZE = 5000
VALIDATION_PER_GROUP = 512
PILOT_ROWS = 15000
MAX_TOKENS = MAX_MODEL_FRAGMENTS + 1
COLUMNS = (*PEAK_COLUMNS, FORMULA_COLUMN, "adduct", "precursor_mz", "instrument_type", LABEL, KEY)
DTYPE = np.dtype([
    ("forms", np.uint16, (MAX_TOKENS, len(chem_utils.VALID_ELEMENTS))),
    ("intens", np.float32, MAX_TOKENS), ("types", np.uint8, MAX_TOKENS),
    ("ion", np.uint8), ("instrument", np.uint8), ("length", np.uint8),
    ("target", np.uint8, 512),
])


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def init_worker():
    RDLogger.DisableLog("rdApp.*")


@lru_cache(maxsize=1)
def tautomer_enumerator():
    return rdMolStandardize.TautomerEnumerator()


def canonical_label(smiles):
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or not mol.GetNumAtoms():
        return "", ""
    key = Chem.MolToInchiKey(tautomer_enumerator().Canonicalize(mol)).partition("-")[0]
    return key, rdMolDescriptors.CalcMolFormula(mol)


def _canonical_overlap_chunk(task):
    smiles, excluded = task
    return [label for label in smiles if canonical_label(label)[0] in excluded]


def _select_holdout(labels, order):
    raw_keys, canonical_keys, formulas = set(), set(), set()
    test, positive, negative = [], [], []
    for index in order:
        index = int(index)
        raw_key = labels[KEY][index].as_py()
        if not raw_key or raw_key in raw_keys:
            continue
        adduct = labels["adduct"][index].as_py()
        if len(test) < TEST_SIZE:
            destination = test
        elif adduct == NEGATIVE and len(negative) < VALIDATION_PER_GROUP:
            destination = negative
        elif adduct in SUPPORTED_ADDUCTS and adduct != NEGATIVE and len(positive) < VALIDATION_PER_GROUP:
            destination = positive
        else:
            continue
        key, formula = canonical_label(labels[LABEL][index].as_py())
        if not key or key in canonical_keys:
            continue
        raw_keys.add(raw_key)
        canonical_keys.add(key)
        formulas.add(formula)
        formulas.add(labels[FORMULA_COLUMN][index].as_py())
        destination.append(index)
        if len(positive) == len(negative) == VALIDATION_PER_GROUP:
            break
    if len(test) != TEST_SIZE or len(positive) != VALIDATION_PER_GROUP or len(negative) != VALIDATION_PER_GROUP:
        raise RuntimeError("Could not make the requested molecule-disjoint holdouts")
    return np.sort(test), np.sort(positive + negative), raw_keys, canonical_keys, formulas


def _project_rows(data, indices, columns):
    """Read each row group once, materializing only the selected rows."""
    with pq.ParquetFile(data) as source:
        start = 0
        for group in range(source.num_row_groups):
            end = start + source.metadata.row_group(group).num_rows
            lo, hi = np.searchsorted(indices, [start, end])
            if hi > lo:
                rows = source.read_row_group(group, columns=columns)
                yield rows.take(pa.array(indices[lo:hi] - start))
            start = end


def split_dataset(data, output, workers):
    """Select a seeded 40% of source rows after reserving evaluation molecules."""
    started = perf_counter()
    manifest = output / "split.json"
    stat = data.stat()
    identity = {"path": str(data.resolve()), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}
    if manifest.exists():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        if report["source"] != identity:
            raise RuntimeError("Existing split was created from a different input file")
        return report
    labels = pq.read_table(data, columns=[KEY, LABEL, FORMULA_COLUMN, "adduct"])
    rows = len(labels)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(rows)
    test, validation, raw_keys, canonical_keys, formulas = _select_holdout(labels, order)
    raw_mask = pc.is_in(labels[KEY], value_set=pa.array(sorted(raw_keys), type=labels[KEY].type))
    formula_values = pa.array(sorted(f for f in formulas if f), type=labels[FORMULA_COLUMN].type)
    candidate_mask = pc.is_in(labels[FORMULA_COLUMN], value_set=formula_values)
    candidate_mask = pc.or_(candidate_mask, pc.is_null(labels[FORMULA_COLUMN]))
    candidates = pc.unique(pc.filter(labels[LABEL], pc.and_not(candidate_mask, raw_mask))).to_pylist()
    print(f"Checking {len(candidates):,} additional unique SMILES in holdout formula groups.", flush=True)
    tasks = ((candidates[i:i + 512], canonical_keys) for i in range(0, len(candidates), 512))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        alternate = [label for chunk in pool.map(_canonical_overlap_chunk, tasks, buffersize=2 * workers)
                     for label in chunk]
    alternate_mask = pc.is_in(labels[LABEL], value_set=pa.array(alternate, type=labels[LABEL].type))
    excluded = pc.or_(raw_mask, alternate_mask).to_numpy()
    selected = np.sort(order[~excluded[order]][:int(rows * TRAIN_FRACTION)])
    if selected.size != int(rows * TRAIN_FRACTION):
        raise RuntimeError("Insufficient rows after excluding held-out molecules")
    adducts = pc.value_counts(labels["adduct"].take(pa.array(test))).to_pylist()
    del labels
    np.save(output / "train_rows.npy", selected, allow_pickle=False)
    pilot = np.sort(rng.choice(selected, size=PILOT_ROWS, replace=False))
    np.save(output / "pilot_rows.npy", pilot, allow_pickle=False)
    for name, indices in (("test", test), ("validation", validation)):
        path = output / f"{name}.parquet"
        with pq.ParquetWriter(path, pq.read_schema(data)) as writer:
            for table in _project_rows(data, indices, columns=None):
                writer.write_table(table)
    report = {
        "source": identity, "seed": SEED, "source_rows": rows, "fraction": TRAIN_FRACTION,
        "selected_train_rows": len(selected), "pilot_selected_rows": len(pilot),
        "test_spectra": len(test), "test_adducts": {str(a["values"]): a["counts"] for a in adducts},
        "validation_spectra": len(validation), "rows_excluded_by_holdout": int(excluded.sum()),
        "additional_tautomer_smiles_excluded": len(alternate),
        "seconds": perf_counter() - started,
        "holdout": "One spectrum per supplied and RDKit canonical connectivity key. Training excludes "
                   "supplied keys plus matching canonical keys within compatible molecular-formula groups.",
    }
    write_json(manifest, report)
    return report


@lru_cache(maxsize=10000)
def _target(smiles):
    return np.packbits(fingerprint_array(MORGAN.GetFingerprint(achiral_molecule(smiles or ""))))


def _prepare_chunk(rows, *, include_positions=False):
    records = np.empty(len(rows), dtype=DTYPE)
    records[...] = 0
    skipped, used = Counter(), Counter()
    positions = []
    count = 0
    for position, row in enumerate(rows):
        feature, reason = spectrum_to_mist(row)
        if reason:
            skipped[reason] += 1
            if row["adduct"] == NEGATIVE:
                skipped[f"negative:{reason}"] += 1
            continue
        try:
            target = _target(row[LABEL])
        except ValueError:
            skipped["invalid_reference_smiles"] += 1
            if row["adduct"] == NEGATIVE:
                skipped["negative:invalid_reference_smiles"] += 1
            continue
        size = int(feature["num_peaks"])
        record = records[count]
        record["forms"][:size] = feature["form_vec"].numpy()
        record["intens"][:size] = feature["intens"].numpy()
        record["types"][:size] = feature["types"].numpy()
        record["ion"] = feature["ion_vec"][0]
        record["instrument"] = feature["instruments"]
        record["length"] = size
        record["target"] = target
        used[row["adduct"]] += 1
        if include_positions:
            positions.append(position)
        count += 1
    result = records[:count], skipped, used
    return (*result, positions) if include_positions else result


def _chunk_rows(data, indices):
    tables = _project_rows(data, indices, COLUMNS) if indices is not None else (
        batch for batch in pq.ParquetFile(data).iter_batches(batch_size=1024, columns=COLUMNS))
    for table in tables:
        for start in range(0, len(table), 1024):
            yield table.slice(start, 1024).to_pylist()


def prepare_cache(data, output, name, workers, indices=None):
    started = perf_counter()
    path = output / f"{name}.bin"
    manifest = output / f"{name}_cache.json"
    if manifest.exists():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        if path.stat().st_size != report["usable_spectra"] * DTYPE.itemsize:
            raise RuntimeError(f"Cache size is inconsistent for {path}")
        return np.memmap(path, dtype=DTYPE, mode="r"), report
    examined = len(indices) if indices is not None else pq.ParquetFile(data).metadata.num_rows
    skipped, used = Counter(), Counter()
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream, ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        chunks = pool.map(_prepare_chunk, _chunk_rows(data, indices), buffersize=2 * workers)
        for index, (records, reasons, adducts) in enumerate(chunks, start=1):
            records.tofile(stream)
            skipped.update(reasons)
            used.update(adducts)
            if index % 64 == 0:
                print(f"{name} cache | {used.total():,} usable spectra prepared", flush=True)
    count = used.total()
    if not count:
        raise RuntimeError(f"No usable spectra for {name}: {skipped}")
    if count + sum(n for reason, n in skipped.items() if not reason.startswith("negative:")) != examined:
        raise RuntimeError(f"Cache accounting failed for {name}")
    temporary.replace(path)
    report = {"selected_spectra": examined, "usable_spectra": count, "usable_by_adduct": dict(used),
              "skip_counts": dict(skipped), "seconds": perf_counter() - started}
    write_json(manifest, report)
    return np.memmap(path, dtype=DTYPE, mode="r"), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    init_worker()
    print(json.dumps(split_dataset(args.data, args.output, args.workers), indent=2), flush=True)
    for name, path, indices in (
        ("pilot", args.data, np.load(args.output / "pilot_rows.npy")),
        ("validation", args.output / "validation.parquet", None),
    ):
        _, report = prepare_cache(path, args.output, name, args.workers, indices)
        print(f"{name}: {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()

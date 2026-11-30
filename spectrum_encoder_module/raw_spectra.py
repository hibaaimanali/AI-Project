"""Cache raw CASMI spectra and featurize spectra with optional metadata."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem
import torch

from .data import CATEGORY_COLUMNS, FORMULA_COLUMN, NUMERIC_COLUMNS, PEAK_COLUMNS, clean_peaks, spectrum_features
from .finetune_data import LABEL, _project_rows, _target, init_worker, write_json


MAX_PEAKS = 48
CATEGORIES = (*CATEGORY_COLUMNS, "instrument_type")
COLUMNS = (*PEAK_COLUMNS, *NUMERIC_COLUMNS, *CATEGORIES, FORMULA_COLUMN, LABEL)
FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)([0-9]*)")
PERIODIC_TABLE = Chem.GetPeriodicTable()
ELEMENTS = {PERIODIC_TABLE.GetElementSymbol(index): index - 1 for index in range(1, 119)}
RAW_DTYPE = np.dtype([
    ("mz", np.float32, MAX_PEAKS), ("intensity", np.float16, MAX_PEAKS), ("length", np.uint8),
    ("numeric", np.float32, 4), ("categories", np.uint16, len(CATEGORIES)),
    ("formula", np.uint16, len(ELEMENTS)), ("target", np.uint8, 512), ("source_row", np.int32),
    ("adduct_name", "S64"),
])


def formula_counts(formula):
    counts = np.zeros(len(ELEMENTS), dtype=np.uint16)
    if not isinstance(formula, str):
        return counts
    offset = 0
    for token in FORMULA_TOKEN.finditer(formula):
        element, amount = token.groups()
        if token.start() != offset or element not in ELEMENTS:
            counts.fill(0)
            return counts
        offset = token.end()
        if len(amount) > 5:
            counts.fill(0)
            return counts
        index = ELEMENTS[element]
        counts[index] = min(65535, int(counts[index]) + (int(amount) if amount else 1))
    if offset != len(formula):
        counts.fill(0)
    return counts


def vocabulary(data, output):
    path = output / "raw_vocabulary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    indices = np.load(output / "splits" / "train_rows.npy", allow_pickle=False)
    categories = {name: set() for name in CATEGORIES}
    for table in _project_rows(data, indices, list(CATEGORIES)):
        for name, values in categories.items():
            values.update(value.strip() for value in pc.unique(table[name]).to_pylist() if value and value.strip())
    vocab = {name: {val: i for i, val in enumerate(sorted(values), start=2)}
             for name, values in categories.items()}
    settings = {"max_peaks": MAX_PEAKS, "mz_scale": 1000.0, "energy_scale": 100.0, "vocab": vocab}
    write_json(path, settings)
    return settings


def encode_row(row, settings, *, row_id=0):
    peaks = clean_peaks(row, settings["max_peaks"])
    if peaks is None:
        return None
    _, numeric, categorical = spectrum_features(row, settings, peaks)
    instrument = (row.get("instrument_type") or "").strip()
    ids = [*categorical, settings["vocab"]["instrument_type"].get(instrument, 1) if instrument else 0]
    mz, intens = peaks
    record = np.zeros(1, dtype=RAW_DTYPE)[0]
    length = record["length"] = len(mz)
    record["mz"][:length] = mz
    record["intensity"][:length] = np.sqrt(intens)
    record["numeric"] = numeric
    record["categories"] = ids
    record["formula"] = formula_counts(row.get(FORMULA_COLUMN))
    record["source_row"] = row_id
    adduct = (row.get("adduct") or "").encode("utf-8")
    if len(adduct) > RAW_DTYPE["adduct_name"].itemsize:
        raise ValueError(f"Adduct does not fit cache field: {row['adduct']!r}")
    record["adduct_name"] = adduct
    return record


def _prepare_chunk(task):
    settings, ids, rows = task
    records = np.empty(len(rows), dtype=RAW_DTYPE)
    skipped, adducts = Counter(), Counter()
    count = without_formula = 0
    for row_id, row in zip(ids, rows, strict=True):
        record = encode_row(row, settings, row_id=row_id)
        if record is None:
            skipped["invalid_peaks"] += 1
            continue
        try:
            record["target"] = _target(row[LABEL])
        except ValueError:
            skipped["invalid_reference_smiles"] += 1
            continue
        without_formula += not record["formula"].any()
        adducts[row.get("adduct") or ""] += 1
        records[count] = record
        count += 1
    return records[:count], skipped, adducts, without_formula


def _tasks(data, indices, settings):
    offset = 0
    for table in _project_rows(data, indices, COLUMNS):
        for batch in table.to_batches(max_chunksize=1024):
            end = offset + len(batch)
            yield settings, indices[offset:end], batch.to_pylist()
            offset = end
    if offset != len(indices):
        raise RuntimeError(f"Read {offset:,} rows for {len(indices):,} requested indices")


def _identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def open_cache(output, split):
    path = output / f"raw_{split}.bin"
    report = json.loads((output / f"raw_{split}_cache.json").read_text(encoding="utf-8"))
    if report["record_size"] != RAW_DTYPE.itemsize or path.stat().st_size != report["usable_spectra"] * RAW_DTYPE.itemsize:
        raise RuntimeError(f"Raw cache layout or size changed for {path}")
    return np.memmap(path, dtype=RAW_DTYPE, mode="r"), report


def prepare_cache(data, output, split, settings, workers):
    path = output / f"raw_{split}.bin"
    manifest = output / f"raw_{split}_cache.json"
    index_path = output / "splits" / f"{split}_rows.npy"
    identity = {"source": _identity(data), "indices": _identity(index_path),
                "vocabulary": _identity(output / "raw_vocabulary.json"), "record_size": RAW_DTYPE.itemsize}
    if manifest.exists():
        _, report = open_cache(output, split)
        if any(report[name] != value for name, value in identity.items()):
            raise RuntimeError(f"Raw cache input changed for {path}")
        return report
    indices = np.load(index_path, allow_pickle=False)
    if not len(indices) or indices[0] < 0 or (indices[1:] <= indices[:-1]).any():
        raise ValueError(f"Expected unique ascending source rows in {index_path}")
    skipped, adducts = Counter(), Counter()
    without_formula = 0
    temporary = path.with_suffix(".bin.tmp")
    started = monotonic()
    with temporary.open("wb") as stream, ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        chunks = pool.map(_prepare_chunk, _tasks(data, indices, settings), buffersize=2 * workers)
        for chunk, (records, reasons, names, missing) in enumerate(chunks, start=1):
            records.tofile(stream)
            skipped.update(reasons)
            adducts.update(names)
            without_formula += missing
            if chunk % 128 == 0:
                print(f"Raw {split} cache | {adducts.total():,} usable spectra", flush=True)
    count = adducts.total()
    if not count or count + skipped.total() != len(indices):
        raise RuntimeError(f"Raw cache accounting failed for {split}")
    temporary.replace(path)
    report = {**identity, "selected_spectra": len(indices), "usable_spectra": count,
              "usable_by_adduct": dict(adducts), "usable_without_formula": without_formula,
              "skip_counts": dict(skipped), "seconds": monotonic() - started}
    write_json(manifest, report)
    return report


def raw_features_batch(rows, device):
    lengths = rows["length"].astype(np.int64)
    width = int(lengths.max())
    batch = {"mz": rows["mz"][:, :width].copy(order="C"),
             "intensity": rows["intensity"][:, :width].astype(np.float32),
             "padding": np.arange(width) >= lengths[:, None],
             "numeric": rows["numeric"].copy(order="C"), "categories": rows["categories"].astype(np.int64),
             "formula": rows["formula"].astype(np.float32)}
    return {name: torch.as_tensor(value, device=device) for name, value in batch.items()}


def raw_batch(cache, indices, device):
    rows = cache[indices]
    target = np.unpackbits(rows["target"], axis=1).astype(np.float32)
    return raw_features_batch(rows, device), torch.as_tensor(target, device=device)


def raw_adducts(records):
    return np.char.decode(records["adduct_name"], "utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=6, type=int)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "test"), default=("validation", "train"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = vocabulary(args.data, args.output)
    for split in args.splits:
        report = prepare_cache(args.data, args.output, split, settings, args.workers)
        print(f"Raw {split} cache | {report['usable_spectra']:,}/{report['selected_spectra']:,} usable", flush=True)


if __name__ == "__main__":
    main()

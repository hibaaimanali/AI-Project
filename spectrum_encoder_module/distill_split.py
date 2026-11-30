"""Extend the saved CASMI molecule split to all training rows and all adducts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .finetune_data import (FORMULA_COLUMN, KEY, LABEL, SEED, _select_holdout,
                            canonical_label, init_worker, write_json)


def canonical_keys(batch):
    return [canonical_label(smiles)[0] for smiles in batch]


def take_mask(column, values):
    return pc.is_in(column, value_set=pa.array(sorted(values), type=column.type)).to_numpy().copy()


def create(data, previous, output, workers):
    stat = data.stat()
    manifest = output / "split.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (saved["source"], saved["bytes"], saved["modified_ns"]) != (
                str(data.resolve()), stat.st_size, stat.st_mtime_ns):
            raise ValueError("Saved split belongs to a different dataset")
        for name in ("train", "validation", "test"):
            rows = np.load(output / f"{name}_rows.npy", mmap_mode="r", allow_pickle=False)
            if rows.shape != (saved[name],) or np.any(rows[1:] <= rows[:-1]):
                raise ValueError(f"Saved {name} row indices are inconsistent")
        print(f"Reusing {manifest}", flush=True)
        return
    columns = [KEY, LABEL, FORMULA_COLUMN, "adduct"]
    table = pq.read_table(data, columns=columns)
    order = np.random.default_rng(SEED).permutation(len(table))
    test, validation, _, _, formulas = _select_holdout(table, order)
    held = []
    for name, indices in (("test", test), ("validation", validation)):
        saved = pq.read_table(previous / f"{name}.parquet", columns=columns)
        if not table.take(indices).equals(saved):
            raise ValueError(f"Reconstructed {name} split differs from the saved split")
        labels = set(saved[LABEL].to_pylist())
        held.append((set(saved[KEY].to_pylist()), {canonical_label(s)[0] for s in labels}))
    test_mask, val_mask = [take_mask(table[KEY], keys) for keys, _ in held]
    candidates = take_mask(table[FORMULA_COLUMN], {f for f in formulas if f})
    candidates |= pc.is_null(table[FORMULA_COLUMN]).to_numpy()
    smiles = pc.unique(table[LABEL].filter(candidates & ~(test_mask | val_mask))).to_pylist()
    print(f"Resolving {len(smiles):,} distinct structures in matching formula groups", flush=True)
    chunks = (smiles[i:i + 512] for i in range(0, len(smiles), 512))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        keys = [k for group in pool.map(canonical_keys, chunks, buffersize=2 * workers) for k in group]
    for (_, canonical), mask in zip(held, (test_mask, val_mask)):
        mask |= take_mask(table[LABEL], {s for s, k in zip(smiles, keys) if k in canonical})
    if np.any(test_mask & val_mask):
        raise ValueError("Test and validation molecule groups overlap")
    train = np.flatnonzero(~(test_mask | val_mask))
    prior_train = np.load(previous / "train_rows.npy")
    if np.any((test_mask | val_mask)[prior_train]):
        raise ValueError("Prior teacher training split overlaps new holdout")
    # Keep the original representative readings, then sample the rest without
    # regard to adduct, instrument, or whether MIST can encode them.
    remaining = np.setdiff1d(np.flatnonzero(val_mask), validation, assume_unique=True)
    extra_count = min(8192 - len(validation), len(remaining))
    extra = np.random.default_rng(SEED).choice(remaining, extra_count, replace=False)
    val = np.sort(np.concatenate((validation, extra)))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", val), ("test", test)):
        np.save(output / f"{name}_rows.npy", rows, allow_pickle=False)
    report = dict(source=str(data.resolve()), bytes=stat.st_size, modified_ns=stat.st_mtime_ns,
                  source_rows=len(table), train=len(train), validation=len(val), test=len(test),
                  excluded_test_molecule_rows=int(test_mask.sum()),
                  excluded_validation_molecule_rows=int(val_mask.sum()),
                  validation_adducts={str(x["values"]): x["counts"] for x in
                                     pc.value_counts(table["adduct"].take(val)).to_pylist()})
    write_json(output / "split.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    init_worker()
    create(args.data, args.previous, args.output, args.workers)

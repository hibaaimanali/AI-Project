"""Cache official-library fragment hints for loss screening and MIST training."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic

import numpy as np
from rdkit import rdBase

from SMILES_decoder_module.fingerprint import FP_BITS
from .casmi_formula import ADDUCT_MASS
from .casmi_fragment_data import canonical_formula
from .casmi_library_benchmark import CACHE
from .casmi_scoring import connectivity_key
from .finetune_data import KEY, LABEL, write_json
from .library_hint_smoke import SHIFTS, fragment_support
from .peak_group_data import SEED, rows_at, sources
from .peak_group_retrieval import alignment


BIN = 0.05
STRIDE = 131072
ANCHOR_PEAKS = 8


def keys(adduct, precursor_bins, peak_bins):
    return (adduct * STRIDE + precursor_bins) * STRIDE + peak_bins


def measured(source, indices):
    return source.data["spectra"][indices], source.data["precursor"][indices], source.adduct[indices]


class OfficialLibrary:
    def __init__(self, source, indices, excluded):
        self.records, self.precursors, self.adducts = measured(source, indices)
        self.rows = rows_at(source, indices, [KEY, LABEL, "molecular_formula"])
        self.excluded = excluded
        mz = self.records["mz"][:, :ANCHOR_PEAKS]
        eligible = np.array([bool(r[KEY] and r[LABEL] and r[KEY] not in excluded) for r in self.rows])
        valid = eligible[:, None] & (mz >= 15) & (mz < BIN * STRIDE)
        valid &= (np.isfinite(self.precursors) & (self.precursors > 0) & (self.precursors < BIN * STRIDE))[:, None]
        positions, slots = np.nonzero(valid)
        entries = keys(self.adducts[positions], np.floor(self.precursors[positions] / BIN).astype(np.int64),
                       np.floor(mz[positions, slots] / BIN).astype(np.int64))
        order = entries.argsort()
        self.keys, self.positions = entries[order], positions[order].astype(np.int32)

    @staticmethod
    def spectrum(record, precursor):
        length = int(record["length"])
        order = np.argsort(record["mz"][:length])
        intensity = record["intensity"][:length][order].astype(np.float64)
        return (record["mz"][:length][order].astype(np.float64),
                intensity / max(1e-12, np.linalg.norm(intensity)), float(precursor))

    @lru_cache(maxsize=16384)
    def reference(self, pos):
        row = self.rows[pos]
        return (connectivity_key(row[LABEL]), row[LABEL], canonical_formula(row["molecular_formula"]),
                self.spectrum(self.records[pos], self.precursors[pos]))

    def evidence(self, record, precursor, adduct, adduct_name, label, raw_key):
        if adduct_name not in ADDUCT_MASS or not np.isfinite(precursor) or precursor <= 0 or record["length"] < 4:
            return np.zeros(FP_BITS, np.float32), 0
        peaks = record["mz"][:min(int(record["length"]), ANCHOR_PEAKS)]
        peaks = np.unique(np.floor(peaks[peaks >= 15] / BIN).astype(np.int64))
        expected = np.unique(np.floor((precursor + SHIFTS) / BIN).astype(np.int64))
        offsets = np.arange(-1, 2)
        grid = keys(adduct, (expected[:, None] + offsets).reshape(-1, 1),
                    (peaks[:, None] + offsets).ravel()[None, :])
        probes = np.unique(grid)
        lo, hi = np.searchsorted(self.keys, probes), np.searchsorted(self.keys, probes, side="right")
        parts = [self.positions[a:b] for a, b in zip(lo, hi, strict=True) if 0 < b - a <= 200]
        if not parts:
            return np.zeros(FP_BITS, np.float32), 0
        refs, votes = np.unique(np.concatenate(parts), return_counts=True)
        # Fine alignment resolves noisy precursor and fragment bins.
        shortlist = refs[np.argsort(-votes, kind="stable")[:28]]
        query = self.spectrum(record, precursor)
        query_key = connectivity_key(label)
        matches = {}
        for pos in shortlist:
            if self.rows[pos][KEY] == raw_key:
                continue
            key, smiles, formula, ref = self.reference(int(pos))
            if not key or key == query_key or key in self.excluded:
                continue
            if np.array_equal(query[0], ref[0]) and np.array_equal(query[1], ref[1]):
                continue
            score, pairs = alignment(query, ref)
            if score < 0.50 or len(pairs) < 4 or sum(pair[3] == 0 for pair in pairs) < 2:
                continue
            if key not in matches or score > matches[key][0]:
                matches[key] = (score, smiles, formula, ref, pairs)
        best = dict(sorted(matches.items(), key=lambda match: -match[1][0])[:4])
        return fragment_support({"adduct": adduct_name}, query, best), len(best)


def prepare(output, pilot_size, train_size, references, validation_size, additional_size=0):
    output.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    data = sources()
    rng = np.random.default_rng(SEED)
    reference_rows = json.loads(Path("experiments/results/analog_fp_smoke_buddy_formulas/molecules.json").read_text())
    test_indices = np.array([row["position"] for row in reference_rows])
    assert np.array_equal(data["test"].data["source_rows"][test_indices], [row["source_row"] for row in reference_rows])
    train = rng.choice(len(data["train"]), train_size, replace=False)
    validation = np.sort(rng.choice(len(data["validation"]), validation_size, replace=False))
    adduct_names = {v: k for k, v in json.loads((CACHE / "data.json").read_text())["adducts"].items()}

    def metadata(split, indices):
        order = indices.argsort()
        labels = rows_at(data[split], indices[order], [KEY, LABEL])
        return [labels[i] for i in order.argsort()]

    val_rows = metadata("validation", validation)
    test_rows = metadata("test", test_indices)
    excluded = {row[KEY] for row in val_rows + test_rows}
    excluded.update(connectivity_key(row[LABEL]) for row in val_rows + test_rows)
    anchor = np.sort(rng.choice(len(data["train"]), references, replace=False))
    print(f"Building official CASMI library from {len(anchor):,} training readings", flush=True)
    library = OfficialLibrary(data["train"], anchor, excluded)
    print(f"Indexed {len(library.keys):,} precursor and fragment pairs", flush=True)

    def save(name, split, indices, labels):
        records, precursors, adducts = measured(data[split], indices)
        hints = np.empty((len(indices), FP_BITS), dtype=np.float16)
        counts = np.zeros(len(indices), np.uint8)
        with rdBase.BlockLogs():
            for j, (rec, mass, adduct, row) in enumerate(zip(records, precursors, adducts, labels, strict=True)):
                hints[j], counts[j] = library.evidence(rec, mass, int(adduct), adduct_names.get(adduct),
                                                       row[LABEL], row[KEY])
                if (j + 1) % 1000 == 0:
                    print(f"{name} hints {j + 1:,}/{len(indices):,}", flush=True)
        path = output / f"{name}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, indices=indices, hints=hints, neighbors=counts)
        temporary.replace(path)
        return dict(readings=len(indices), with_neighbors=int((counts > 0).sum()),
                    with_hints=int(hints.any(1).sum()), seconds=round(monotonic() - start, 1))

    if additional_size:
        with np.load(output / "pilot.npz", allow_pickle=False) as pilot_data:
            saved_pilot = pilot_data["indices"]
        with np.load(output / "train.npz", allow_pickle=False) as train_data:
            saved_train = train_data["indices"]
        if not (np.array_equal(saved_pilot, np.sort(train[:pilot_size]))
                and np.array_equal(saved_train, np.sort(train[pilot_size:]))):
            raise ValueError("Additional shards require the original data preparation settings.")
        available = np.ones(len(data["train"]), dtype=bool)
        available[train] = False
        extra = np.random.default_rng(SEED + 1).choice(np.flatnonzero(available), additional_size, replace=False)
        extras = {}
        for offset in range(0, len(extra), 10000):
            name = f"extra_{offset // 10000 + 1}"
            indices = np.sort(extra[offset:offset + 10000])
            extras[name] = save(name, "train", indices, metadata("train", indices))
            write_json(output / "extra_data.json", extras)
            print(f"Additional training data ready: {name} {extras[name]}", flush=True)
        return

    report = {"references": references, "excluded_holdout_keys": len(excluded), "seed": SEED}
    report["validation"] = save("validation", "validation", validation, val_rows)
    report["test"] = save("test", "test", test_indices, test_rows)
    pilot = np.sort(train[:pilot_size])
    report["pilot"] = save("pilot", "train", pilot, metadata("train", pilot))
    write_json(output / "pilot_ready.json", report)
    print(f"Pilot ready {report}", flush=True)
    continuation = np.sort(train[pilot_size:])
    if len(continuation):
        report["train"] = save("train", "train", continuation, metadata("train", continuation))
    write_json(output / "data.json", report)
    print(f"Full training data ready {report}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-size", type=int, default=2500)
    parser.add_argument("--train-size", type=int, default=30000)
    parser.add_argument("--references", type=int, default=240000)
    parser.add_argument("--validation-size", type=int, default=512)
    parser.add_argument("--additional-size", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.pilot_size <= args.train_size or min(args.references, args.validation_size) < 1:
        parser.error("Use positive sizes and include the pilot within the training sample.")
    if args.additional_size < 0:
        parser.error("Additional size must be nonnegative.")
    prepare(args.output, args.pilot_size, args.train_size, args.references, args.validation_size, args.additional_size)

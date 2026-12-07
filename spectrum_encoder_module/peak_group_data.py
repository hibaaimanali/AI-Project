"""Cache public-library evidence on the existing CASMI connectivity splits."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from .casmi_fragment_mist import Spectra
from .casmi_library_benchmark import ARTIFACTS, CACHE, DATA
from .casmi_scoring import connectivity_key
from .finetune_data import KEY, LABEL, _project_rows, write_json
from .native_mist import MAX_PEAKS
from .peak_group_retrieval import HINT_SIZE, ReferenceLibrary


ROOT = ARTIFACTS / "peak_group_retrieval"
PRIOR = ARTIFACTS / "casmi_fragment_mist_full_12h"
SEED = 1037
TEST_SIZE = 1000


def sources():
    adducts = json.loads((CACHE / "data.json").read_text())["adducts"]
    return {name: Spectra(PRIOR / "data" / name, adducts) for name in ("train", "validation", "test")}


def rows_at(spectrum, indices, columns):
    return [row for table in _project_rows(DATA, spectrum.data["source_rows"][indices], columns)
            for row in table.to_pylist()]


def prepare(library_path, out, smoke, train_size, test_size=TEST_SIZE):
    out.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    spectra = sources()
    validation_rows = rows_at(spectra["validation"], np.arange(len(spectra["validation"])), [KEY, LABEL])
    test_rows = rows_at(spectra["test"], np.arange(len(spectra["test"])), [KEY, LABEL])
    print(f"Checking connectivity for {len(validation_rows) + len(test_rows):,} held-out spectra", flush=True)
    validation_keys = np.array([connectivity_key(row[LABEL]) or row[KEY] for row in validation_rows])
    excluded = {row[KEY] for row in validation_rows + test_rows} | set(validation_keys)
    excluded.update(connectivity_key(row[LABEL]) for row in test_rows)
    print(f"Indexing GNPS reference spectra with {len(excluded):,} held-out keys excluded", flush=True)
    rng = np.random.default_rng(SEED)
    valid_groups = rng.permutation(np.unique(validation_keys))
    adapt_pool = np.flatnonzero(np.isin(validation_keys, valid_groups[:len(valid_groups) * 4 // 5]))
    valid_pool = np.setdiff1d(np.arange(len(validation_keys)), adapt_pool)
    sizes = dict(train=96 if smoke else train_size, validation=32 if smoke else 512,
                 adapt=64 if smoke else 4800, test=24 if smoke else test_size)
    pools = dict(train=np.arange(len(spectra["train"])), validation=valid_pool, adapt=adapt_pool,
                 test=np.arange(len(spectra["test"])))
    if not 1 <= sizes["test"] <= len(pools["test"]):
        raise ValueError(f"Test size must be between 1 and {len(pools['test']):,}")
    library = ReferenceLibrary(library_path, excluded)
    print(f"Indexed {len(library.references):,} GNPS spectra. Excluded {len(excluded):,} held-out keys.", flush=True)
    report = {}
    for name, size in sizes.items():
        source = spectra["validation" if name == "adapt" else name]
        indices = np.sort(rng.choice(pools[name], min(size, len(pools[name])), replace=False))
        records = rows_at(source, indices, [KEY, LABEL, "precursor_mz", "adduct"])
        hints = np.zeros((len(indices), MAX_PEAKS, 2, HINT_SIZE), dtype=np.float16)
        neighbors = np.zeros(len(indices), dtype=np.int16)
        keep = np.ones(len(indices), dtype=bool)
        for j, (i, row) in enumerate(zip(indices, records, strict=True)):
            query_key = connectivity_key(row[LABEL]) or row[KEY]
            if name == "train" and (query_key in excluded or row[KEY] in excluded):
                keep[j] = False
                continue
            hints[j], neighbors[j] = library.hints(source.data["spectra"][i], row["precursor_mz"] or 0,
                                                  row["adduct"], query_key)
            if (j + 1) % 2000 == 0:
                print(f"Retrieved {j + 1:,}/{len(indices):,} {name} spectra in {monotonic() - started:.0f}s", flush=True)
        with (out / f"{name}.tmp").open("wb") as stream:
            np.savez(stream, indices=indices[keep], hints=hints[keep], neighbors=neighbors[keep])
        (out / f"{name}.tmp").replace(out / f"{name}.npz")
        report[name] = {"spectra": int(keep.sum()), "excluded_overlap": int((~keep).sum()),
                        "has_reference": int((neighbors > 0).sum()),
                        "has_subformula_hint": int(hints[..., -1].any(axis=(1, 2)).sum())}
        print(f"{name} retrieval {report[name]}", flush=True)
    if not any(item["has_subformula_hint"] for item in report.values()):
        raise RuntimeError("GNPS alignment supplied zero fragment hints")
    with library_path.open("rb") as stream:
        library_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(out / "retrieval.json", {"splits": report, "smoke": smoke, "library": str(library_path),
                                      "library_sha256": library_sha, "references": len(library.references),
                                      "seconds": monotonic() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "gnps-library.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-size", type=int, default=50000)
    parser.add_argument("--test-size", type=int, default=TEST_SIZE)
    args = parser.parse_args()
    prepare(args.library, args.output, args.smoke, args.train_size, args.test_size)

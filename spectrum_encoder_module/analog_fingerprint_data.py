"""Prepare connectivity-held-out peak and Morgan evidence for fingerprint edits."""

from collections import Counter
from functools import lru_cache
from itertools import product
from time import monotonic

import numpy as np
from rdkit import rdBase

from SMILES_decoder_module.fingerprint import FP_BITS, MORGAN, achiral_molecule
from .casmi_formula import ADDUCT_MASS, PROTON, formula_mass, infer_formulas
from .casmi_fragment_data import ELEMENTS, MASSES, canonical_formula, fragment_bank
from .casmi_library import _peaks
from .casmi_library_benchmark import MEASUREMENTS
from .casmi_scoring import connectivity_key
from .finetune_data import KEY, LABEL, write_json
from .peak_group_data import SEED, rows_at, sources
from .peak_group_retrieval import ReferenceLibrary


NEIGHBORS = 4
PEAKS = 32
TOKEN_SIZE = 9 + 2 * len(ELEMENTS)
STRONG_SCORE = 0.55
STRONG_MATCHES = 5


@lru_cache(maxsize=1)
def mass_deltas():
    # Small signed changes, ordered by exact mass for range lookup.
    deltas = []
    for values in product(range(-2, 3), range(-8, 9), range(-2, 3), range(-3, 4), *([range(-1, 2)] * 6)):
        if sum(map(abs, values)) <= 9 and sum(abs(v) for v in values[4:]) <= 1:
            deltas.append(values)
    values = np.asarray(deltas, dtype=np.int16)
    masses = values @ MASSES
    order = masses.argsort()
    return masses[order], values[order]


def delta_features(observed, vectors, tolerance):
    masses, values = mass_deltas()
    lo, hi = np.searchsorted(masses, [observed - tolerance, observed + tolerance])
    options = values[lo:hi]
    if len(vectors) and len(options):
        options = options[((vectors[:, None, :] + options) >= 0).all(axis=-1).any(axis=0)]
    if not len(options):
        return np.zeros(len(ELEMENTS)), 0
    order = np.argsort(np.abs(options).sum(axis=1), kind="stable")
    return options[order[:4]].mean(axis=0), len(options)


def evidence(query, reference, matches):
    _, smiles, formula, adduct, (rmz, rw, rprec) = reference
    qmz, qw, qprec = query
    proton = -PROTON if adduct.endswith("-") else PROTON
    shifts = sorted({proton, ADDUCT_MASS[adduct]})
    bank = fragment_bank(smiles, formula)
    support = np.zeros(FP_BITS, dtype=np.float32)
    tokens = np.zeros((PEAKS, TOKEN_SIZE), dtype=np.float32)
    used_q = {i for _, i, _, _ in matches}
    used_r = {j for _, _, j, _ in matches}
    for n, (strength, i, j, mode) in enumerate(matches[:16]):
        observed = qmz[i] - rmz[j]
        tolerance = max(0.012, rmz[j] * 25e-6)
        vectors = np.empty((0, len(ELEMENTS)), dtype=np.int16)
        if bank is not None:
            masses, formulas, bits = bank
            mask = (np.abs(masses[:, None] + shifts - rmz[j]) <= tolerance).any(axis=1)
            vectors = np.unique(formulas[mask], axis=0)
            if len(vectors) and mode == 0:
                common = np.unpackbits(np.bitwise_and.reduce(bits[mask]))
                np.maximum(support, common * qw[i] / np.sqrt(len(vectors)), out=support)
        delta, options = delta_features(observed, vectors, tolerance) if mode else (np.zeros(len(ELEMENTS)), 0)
        tokens[n] = (1, mode == 0, mode == 1, qmz[i] / 500, rmz[j] / 500, qw[i], rw[j],
                     observed / 100, np.log1p(options) / 4,
                     *(vectors.mean(axis=0) / 20 if len(vectors) else np.zeros(len(ELEMENTS))), *(delta / 8))
    for axis, (mz, weights, used) in enumerate(((qmz, qw, used_q), (rmz, rw, used_r))):
        strongest = [i for i in np.argsort(-weights) if i not in used][:8]
        for n, i in enumerate(strongest, 16 + axis * 8):
            tokens[n, 0] = 1
            tokens[n, 3 + axis] = mz[i] / 500
            tokens[n, 5 + axis] = weights[i]
    score = sum(match[0] for match in matches)
    context = [score, len(matches) / 20, qprec / 500, rprec / 500, (qprec - rprec) / 100]
    return tokens, np.rint(support * 255).astype(np.uint8), context


@lru_cache(maxsize=8192)
def fingerprint(smiles):
    return MORGAN.GetFingerprintAsNumPy(achiral_molecule(smiles))


def cohort(source, count, rng, *, unique=False):
    positions = np.sort(rng.choice(len(source), count * 2 if unique else count, replace=False))
    rows = rows_at(source, positions, [*MEASUREMENTS, KEY, LABEL, "molecular_formula"])
    chosen = []
    seen = set()
    # The read is sorted for Parquet projection. Shuffle before deduplication.
    for index in rng.permutation(len(rows)):
        row = rows[index]
        key = connectivity_key(row[LABEL])
        if key and (not unique or key not in seen):
            chosen.append((int(positions[index]), row, key))
            seen.add(key)
        if len(chosen) == count:
            break
    if unique and len(chosen) != count:
        raise RuntimeError("Could not select the requested number of distinct test molecules")
    return chosen


def prepare(library_path, output, train_size, test_size, *, recover_pairs=False):
    started = monotonic()
    rng = np.random.default_rng(SEED)
    spectra = sources()
    excluded = set()
    for name in ("validation", "test"):
        source = spectra[name]
        for row in rows_at(source, np.arange(len(source)), [KEY, LABEL]):
            excluded.update((row[KEY], connectivity_key(row[LABEL])))
    print(f"Indexing GNPS with {len(excluded):,} held-out keys excluded", flush=True)
    library = ReferenceLibrary(library_path, excluded, workers=4)
    assert not any(reference[0] in excluded for reference in library.references)
    print(f"Indexed {len(library.references):,} references in {monotonic() - started:.0f}s", flush=True)
    frequencies = Counter(dict((key, formula) for key, _, formula, _, _ in library.references).values())
    masses = sorted((formula_mass(formula), formula) for formula in frequencies)
    catalogue = frequencies, np.array([m for m, _ in masses]), [f for _, f in masses]
    meta = {}
    for split, count in (("train", train_size), ("validation", 512), ("test", test_size)):
        source = spectra[split]
        rows = cohort(source, count, rng, unique=split == "test")
        fields = ("query", "raw", "target", "tokens", "support", "context")
        arrays = {field: [] for field in fields}
        saved_pairs = None
        if recover_pairs and split != "test":
            with np.load(output / f"{split}.npz", allow_pickle=False) as cache:
                saved_pairs = cache["query"]
        meta[split] = []
        for position, row, key in rows:
            if split == "train" and (key in excluded or row[KEY] in excluded):
                continue
            precursor = row["precursor_mz"]
            query_id = len(meta[split])
            neighbors = []
            if precursor is not None and np.isfinite(precursor) and precursor > 0:
                mz, weight = _peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], precursor)
                query = (mz, weight, precursor)
                neighbors = library.neighbors(query, row["adduct"], key, limit=NEIGHBORS, shortlist=48, min_score=0.15)
            info = dict(position=position, source_row=int(source.data["source_rows"][position]), key=key,
                        neighbors=[], truth_formula=canonical_formula(row["molecular_formula"]))
            if split == "test":
                hypotheses = infer_formulas([row], catalogue, 3)["formula_candidates"]
                info["formulas"] = [candidate["formula"] for candidate in hypotheses]
            meta[split].append(info)
            if saved_pairs is None:
                target = np.packbits(fingerprint(row[LABEL]))
            for score, index, matches in neighbors:
                ref = library.references[index]
                if saved_pairs is not None:
                    arrays["query"].append(query_id)
                else:
                    tokens, support, context = evidence(query, ref, matches)
                    values = query_id, np.packbits(fingerprint(ref[1])), target, tokens, support, context
                    for name, value in zip(fields, values, strict=True):
                        arrays[name].append(value)
                info["neighbors"].append(dict(key=ref[0], smiles=ref[1], formula=ref[2], score=score,
                                              matches=len(matches), direct=sum(mode == 0 for *_, mode in matches)))
            if (query_id + 1) % 1000 == 0:
                print(f"{split}: {query_id + 1:,} spectra, {len(arrays['query']):,} pairs", flush=True)
        if saved_pairs is not None:
            if not np.array_equal(saved_pairs, arrays["query"]):
                raise RuntimeError(f"Recovered {split} neighbor counts differ from the saved pairs.")
        else:
            payload = dict(zip(fields, (np.int32, np.uint8, np.uint8, np.float16, np.uint8, np.float32), strict=True))
            np.savez(output / f"{split}.npz", **{k: np.asarray(arrays[k], dtype=dtype) for k, dtype in payload.items()})
        print(f"{split}: {len(meta[split]):,} spectra, {len(arrays['query']):,} pairs", flush=True)
    write_json(output / "cohort.json", meta)
    write_json(output / "data.json", dict(library=str(library_path), references=len(library.references),
                                         excluded_held_out_keys=len(excluded), seed=SEED,
                                         train_size=train_size, test_size=test_size,
                                         seconds=round(monotonic() - started, 1)))

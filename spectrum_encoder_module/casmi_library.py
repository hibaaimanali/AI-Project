"""Retrieve CASMI candidates from the official training spectral library."""

from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq


PRECURSOR_PPM = 20
MIN_COSINE = 0.55
MIN_MATCHED_PEAKS = 5


def _peaks(mzs, intensities, precursor):
    mzs = np.asarray(mzs, dtype=np.float64)
    intensities = np.asarray(intensities, dtype=np.float64)
    if mzs.ndim != 1 or mzs.shape != intensities.shape or not mzs.size:
        return np.empty(0), np.empty(0)
    keep = np.isfinite(mzs) & np.isfinite(intensities) & (mzs > 0) & (mzs < precursor - 0.5) & (intensities > 0)
    mzs, intensities = mzs[keep], intensities[keep]
    if not mzs.size:
        return mzs, intensities
    keep = np.argsort(intensities)[-100:]
    keep = keep[np.argsort(mzs[keep])]
    weights = np.sqrt(intensities[keep])
    return mzs[keep], weights / np.linalg.norm(weights)


def _cosine(query, reference):
    mz, weight = query
    ref_mz, ref_weight = reference
    tolerance = np.maximum(0.005, mz * 20e-6)
    start = np.searchsorted(ref_mz, mz - tolerance, side="left")
    end = np.searchsorted(ref_mz, mz + tolerance, side="right")
    matches = [(weight[i] * ref_weight[j], i, j)
               for i in np.flatnonzero(end > start) for j in range(start[i], end[i])]
    used_query, used_ref = set(), set()
    cosine = 0.0
    for product, i, j in sorted(matches, reverse=True):
        if i not in used_query and j not in used_ref:
            cosine += product
            used_query.add(i)
            used_ref.add(j)
    return float(min(cosine, 1.0)), len(used_query)


def spectral_matches(training, queries, *, skip_identical=False, row_indices=None):
    """Keep the best reference match per query spectrum and training connectivity."""
    groups = defaultdict(list)
    for molecule, rows in queries.items():
        for reading, row in enumerate(rows):
            precursor = row["precursor_mz"]
            if not row["adduct"] or precursor is None or not np.isfinite(precursor) or precursor <= 0:
                continue
            peaks = _peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], precursor)
            if len(peaks[0]) >= MIN_MATCHED_PEAKS:
                groups[row["adduct"]].append((precursor, molecule, reading, peaks))
    for group in groups.values():
        group.sort(key=lambda entry: entry[0])
    masses = {adduct: np.asarray([entry[0] for entry in group]) for adduct, group in groups.items()}

    evidence = defaultdict(dict)
    columns = ["adduct", "precursor_mz", "inchikey14", "normalized_smiles",
               "ms2_mzs", "ms2_normalized_intensities"]
    with pq.ParquetFile(training) as source:
        batches = source.iter_batches(batch_size=32768, columns=columns)
        if row_indices is not None:
            from .finetune_data import _project_rows

            batches = (batch for table in _project_rows(training, row_indices, columns)
                       for batch in table.to_batches(max_chunksize=32768))
        for batch in batches:
            adducts = batch.column(0).to_numpy(zero_copy_only=False)
            precursors = batch.column(1).to_numpy(zero_copy_only=False)
            for adduct, query_masses in masses.items():
                rows = np.flatnonzero((adducts == adduct) & np.isfinite(precursors) & (precursors > 0))
                observed = precursors[rows]
                tolerance = observed * PRECURSOR_PPM * 1e-6
                lower = np.searchsorted(query_masses, observed - tolerance, side="left")
                upper = np.searchsorted(query_masses, observed + tolerance, side="right")
                for i in np.flatnonzero(upper > lower):
                    index = int(rows[i])
                    key = batch.column(2)[index].as_py()
                    smiles = batch.column(3)[index].as_py()
                    if not key or not smiles:
                        continue
                    ref = _peaks(batch.column(4)[index].as_py(), batch.column(5)[index].as_py(), observed[i])
                    if len(ref[0]) < MIN_MATCHED_PEAKS:
                        continue
                    for _, molecule, reading, query in groups[adduct][lower[i]:upper[i]]:
                        if skip_identical and np.array_equal(query[0], ref[0]) and np.array_equal(query[1], ref[1]):
                            continue
                        cosine, matched = _cosine(query, ref)
                        if cosine < MIN_COSINE or matched < MIN_MATCHED_PEAKS:
                            continue
                        record = evidence[molecule].setdefault(key, {})
                        previous = record.get(reading)
                        if previous is None or (cosine, matched, smiles) > previous:
                            record[reading] = cosine, matched, smiles
    result = {}
    for molecule, matches in evidence.items():
        ranked = []
        for readings in matches.values():
            strongest = sorted(readings.values(), reverse=True)
            cosine, matched, smiles = strongest[0]
            # A second high-quality reading can distinguish close library hits.
            support = strongest[1][0] if len(strongest) > 1 else 0.0
            score = cosine + 0.12 * support + 0.003 * min(matched, 20)
            ranked.append((score, cosine, matched, smiles))
        result[molecule] = sorted(ranked, reverse=True)
    return result

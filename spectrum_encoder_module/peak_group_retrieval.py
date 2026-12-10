"""Retrieve structured reference spectra and transfer weak fragment evidence."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import batched, islice
import json
import re

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from .casmi_formula import ADDUCT_MASS, PROTON
from .casmi_fragment_data import ELEMENTS, MASSES, element_counts, fragment_bank
from .casmi_library import _peaks
from .casmi_scoring import connectivity_key
from .native_mist import MAX_PEAKS


BIN = 0.025
HINT_SIZE = len(ELEMENTS) + 1
ARRAY_SEPARATOR = re.compile(r"[ \r\n\t,]*")


def json_records(path):
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        if stream.read(1) != "[":
            raise ValueError("Expected a GNPS JSON array")
        buffer = ""
        position = 0
        while True:
            position = ARRAY_SEPARATOR.match(buffer, position).end()
            if buffer.startswith("]", position):
                return
            try:
                item, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                block = stream.read(1024 * 1024)
                if not block:
                    raise ValueError("Incomplete GNPS export") from None
                buffer = buffer[position:] + block
                position = 0
                continue
            yield item
            position = end


def peak_bins(mz, weight, precursor):
    top = np.argsort(weight)[-14:]
    return {(mode, int(value / BIN)) for mode, axis in enumerate((mz, precursor - mz))
            for value in axis[top] if value >= 15}


def alignment(query, reference):
    """Greedily match weighted peaks in fragment m/z or precursor loss."""
    mz, weight, precursor = query
    ref_mz, ref_weight, ref_precursor = reference
    tolerance = np.maximum(0.012, mz * 25e-6)
    matches = []
    for mode, shift in enumerate((0, precursor - ref_precursor)):
        positions = mz - shift
        lo = np.searchsorted(ref_mz, positions - tolerance, side="left")
        hi = np.searchsorted(ref_mz, positions + tolerance, side="right")
        matches.extend((float(weight[i] * ref_weight[j]), i, j, mode)
                       for i in np.flatnonzero(hi > lo) for j in range(lo[i], hi[i]))
    used_query, used_ref, pairs = set(), set(), []
    for score, i, j, mode in sorted(matches, key=lambda item: (-item[0], item[3], item[1], item[2])):
        if i not in used_query and j not in used_ref:
            used_query.add(i)
            used_ref.add(j)
            pairs.append((score, i, j, mode))
    return sum(pair[0] for pair in pairs), pairs


class ReferenceLibrary:
    def __init__(self, path, excluded, *, workers=1, additional=(), record_limit=None):
        self.references = []
        self.postings = defaultdict(list)
        records = islice(json_records(path), record_limit)
        chunks = ((entries, excluded) for entries in batched(records, 128))
        if workers == 1:
            self.references.extend(ref for chunk in map(self.reference_chunk, chunks) for ref in chunk)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = pool.map(self.reference_chunk, chunks, chunksize=1, buffersize=2 * workers)
                self.references.extend(ref for chunk in results for ref in chunk)
        self.references.extend(additional)
        if not self.references:
            raise ValueError("No usable annotated GNPS spectra")
        for i, (_, _, _, adduct, spectrum) in enumerate(self.references):
            for mode, bucket in peak_bins(*spectrum):
                self.postings[adduct, mode, bucket].append(i)

    @staticmethod
    def reference_chunk(task):
        entries, excluded = task
        with rdBase.BlockLogs():
            return [ref for entry in entries if (ref := ReferenceLibrary.parse_reference(entry, excluded)) is not None]

    @staticmethod
    def parse_reference(entry, excluded):
        meta = entry["metadata"]
        adduct = meta.get("ADDUCT")
        if adduct not in ADDUCT_MASS or str(meta.get("MSLEVEL", "2")) != "2":
            return
        smiles = meta.get("SMILES")
        if not smiles or "." in smiles:
            return
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return
        raw_key = Chem.MolToInchiKey(molecule).split("-")[0]
        formula = CalcMolFormula(molecule)
        parent = element_counts(formula)
        if not raw_key or raw_key in excluded or parent is None:
            return
        try:
            precursor = float(meta.get("PEPMASS_EXPERIMENTAL") or meta["PEPMASS"])
            peaks = np.asarray(entry["peaks"], dtype=np.float64)
            if peaks.ndim != 2 or peaks.shape[1] != 2 or not np.isfinite(precursor):
                return
        except (KeyError, TypeError, ValueError):
            return
        if abs(precursor - (parent @ MASSES + ADDUCT_MASS[adduct])) > max(0.04, precursor * 50e-6):
            return
        mz, weight = _peaks(peaks[:, 0], peaks[:, 1], precursor)
        if len(mz) < 4:
            return
        key = connectivity_key(smiles)
        if not key or key in excluded:
            return
        return key, smiles, formula, adduct, (mz, weight, precursor)

    @lru_cache(maxsize=384)
    def transfers(self, i):
        _, smiles, formula, adduct, (mz, _, _) = self.references[i]
        bank = fragment_bank(smiles, formula)
        if bank is None:
            return {}
        masses, vectors, _ = bank
        parent = element_counts(formula)
        proton = -PROTON if adduct.endswith("-") else PROTON
        shifts = np.array([proton, ADDUCT_MASS[adduct]])
        result = {}
        for j, peak in enumerate(mz):
            errors = np.abs(masses[:, None] + shifts - peak).min(axis=1)
            options = np.unique(vectors[errors <= max(0.012, peak * 25e-6)], axis=0)
            if len(options):
                counts = options.mean(axis=0)
                result[j] = counts, parent - counts, 1 / np.sqrt(len(options))
        return result

    def neighbors(self, query, adduct, query_key, *, limit=4, shortlist=32, min_score=0.24):
        """Return distinct-connectivity neighbors with their direct and shifted peak pairs."""
        if len(query[0]) < 3 or adduct not in ADDUCT_MASS:
            return []
        votes = Counter()
        for mode, bucket in peak_bins(*query):
            for offset in (-1, 0, 1):
                matches = self.postings.get((adduct, mode, bucket + offset), ())
                if len(matches) <= 900:
                    votes.update(matches)
        best = {}
        for i, votes_count in votes.most_common(shortlist):
            if votes_count < 2:
                break
            key, _, _, _, spectrum = self.references[i]
            if key == query_key:
                continue
            score, pairs = alignment(query, spectrum)
            if score >= min_score and len(pairs) >= 3 and (key not in best or score > best[key][0]):
                best[key] = score, i, pairs
        return sorted(best.values(), reverse=True)[:limit]

    def hints(self, record, precursor, adduct, query_key):
        hints = np.zeros((MAX_PEAKS, 2, HINT_SIZE), dtype=np.float32)
        length = int(record["length"])
        if length < 3 or adduct not in ADDUCT_MASS or not np.isfinite(precursor) or precursor <= 0:
            return hints, 0
        positions = np.argsort(record["mz"][:length])
        mz = record["mz"][positions].astype(np.float64)
        weight = record["intensity"][positions].astype(np.float64)
        weight /= max(np.linalg.norm(weight), 1e-8)
        neighbors = self.neighbors((mz, weight, precursor), adduct, query_key)
        for score, i, pairs in neighbors:
            transfers = self.transfers(i)
            for strength, q, j, mode in pairs:
                if j in transfers:
                    weight = strength * score * transfers[j][2]
                    hints[positions[q], mode, :-1] += weight * transfers[j][mode]
                    hints[positions[q], mode, -1] += weight
        weights = hints[..., -1:]
        hints[..., :-1] /= np.maximum(weights, 1e-8)
        return hints, len(neighbors)

"""Infer neutral formula hypotheses from unlabeled CASMI precursor and fragment measurements."""

from collections import Counter, defaultdict
from functools import lru_cache
import math
import re

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem

from SMILES_decoder_module.generate import supports_formula


PROTON = 1.007276466621
ELECTRON = 0.000548579909
ELEMENTS = Chem.GetPeriodicTable()
TOKEN = re.compile(r"([A-Z][a-z]?)([1-9][0-9]*)?")
EXPLICIT = ("N", "O", "P", "S", "F", "Cl", "Br", "I")
HALOGENS = ((0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (3, 0, 0, 0), (4, 0, 0, 0),
            (0, 1, 0, 0), (0, 2, 0, 0), (0, 3, 0, 0), (0, 0, 1, 0), (0, 0, 2, 0),
            (0, 0, 0, 1), (1, 1, 0, 0), (0, 1, 1, 0))


@lru_cache(maxsize=None)
def atom_mass(element):
    return ELEMENTS.GetMostCommonIsotopeMass(ELEMENTS.GetAtomicNumber(element))


ADDUCT_MASS = {
    "[M+H]+": PROTON, "[M-H]-": -PROTON,
    "[M+Na]+": atom_mass("Na") - ELECTRON, "[M+K]+": atom_mass("K") - ELECTRON,
    "[M+NH4]+": atom_mass("N") + 3 * atom_mass("H") + PROTON,
    "[M+Cl]-": atom_mass("Cl") + ELECTRON,
    "[M+CH2O2-H]-": atom_mass("C") + 2 * atom_mass("H") + 2 * atom_mass("O") - PROTON,
}
WATER_MASS = 2 * atom_mass("H") + atom_mass("O")
ADDUCT_MASS.update({"[M-H2O+H]+": PROTON - WATER_MASS, "[M-2H2O+H]+": PROTON - 2 * WATER_MASS,
                    "[M-H2O-H]-": -PROTON - WATER_MASS})


@lru_cache(maxsize=65536)
def parse_formula(formula):
    if not isinstance(formula, str):
        return None
    fields = list(TOKEN.finditer(formula))
    if not fields or "".join(match[0] for match in fields) != formula:
        return None
    counts = Counter()
    for field in fields:
        counts[field[1]] += int(field[2] or 1)
    return counts


def format_formula(counts):
    elements = ("C", "H", *sorted(counts.keys() - {"C", "H"})) if counts.get("C") else sorted(counts)
    return "".join(key + (str(counts[key]) if counts[key] > 1 else "") for key in elements if counts.get(key))


@lru_cache(maxsize=65536)
def formula_mass(formula):
    counts = parse_formula(formula)
    return sum(atom_mass(atom) * count for atom, count in counts.items())


def formula_catalogue(training, *, row_indices=None):
    columns = ["molecular_formula"]
    if row_indices is None:
        with pq.ParquetFile(training) as source:
            return _catalogue(source.iter_batches(batch_size=131072, columns=columns))
    from .finetune_data import _project_rows
    return _catalogue(_project_rows(training, row_indices, columns))


def _catalogue(batches):
    frequencies = Counter()
    for batch in batches:
        for entry in pc.value_counts(batch.column(0)).to_pylist():
            if entry["values"]:
                frequencies[entry["values"]] += entry["counts"]
    supported = Counter()
    for formula, count in frequencies.items():
        parsed = parse_formula(formula)
        if parsed and parsed.get("C") and supports_formula(formula):
            supported[format_formula(parsed)] += count
    ordered = sorted((formula_mass(formula), formula) for formula in supported)
    return supported, np.asarray([mass for mass, _ in ordered]), [formula for _, formula in ordered]


@lru_cache(maxsize=1)
def _element_grid():
    nop_s = np.indices((14, 36, 4, 4), dtype=np.int16).reshape(4, -1).T
    halogens = np.asarray(HALOGENS, dtype=np.int16)
    grid = np.column_stack((np.repeat(nop_s, len(halogens), axis=0), np.tile(halogens, (len(nop_s), 1))))
    masses = np.asarray([atom_mass(element) for element in EXPLICIT])
    nominal_mass = np.rint(masses).astype(np.int64)
    return grid, grid @ masses, grid @ nominal_mass


def enumerate_formulas(neutral_mass, ppm=14):
    counts, heavy_exact, heavy_nominal = _element_grid()
    allowed = heavy_exact < neutral_mass - 12
    counts, heavy_exact, heavy_nominal = counts[allowed], heavy_exact[allowed], heavy_nominal[allowed]
    hydrogen_mass = atom_mass("H")
    result = set()
    for nominal in range(round(neutral_mass) - 2, round(neutral_mass) + 3):
        assumed_hydrogen = nominal - heavy_nominal
        carbon = np.rint((neutral_mass - heavy_exact - assumed_hydrogen * hydrogen_mass) /
                         (12 - 12 * hydrogen_mass)).astype(np.int64)
        hydrogen = assumed_hydrogen - 12 * carbon
        exact = heavy_exact + 12 * carbon + hydrogen_mass * hydrogen
        dbe2 = 2 + 2 * carbon + counts[:, 0] + counts[:, 2] - hydrogen - counts[:, 4:].sum(axis=1)
        valid = ((carbon >= 1) & (hydrogen >= 0) & (dbe2 >= 0) & (dbe2 % 2 == 0)
                 & (abs(exact - neutral_mass) <= neutral_mass * ppm * 1e-6))
        for row in np.flatnonzero(valid):
            formula = format_formula({"C": int(carbon[row]), "H": int(hydrogen[row]),
                                      **dict(zip(EXPLICIT, map(int, counts[row]), strict=True))})
            if supports_formula(formula):
                result.add(formula)
    return result


def _fragments(rows, count=16):
    peaks = defaultdict(list)
    for row in rows:
        mz = np.asarray(row["ms2_mzs"], dtype=np.float64)
        intensity = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
        if mz.ndim != 1 or mz.shape != intensity.shape or not mz.size:
            continue
        retained = np.isfinite(mz) & np.isfinite(intensity) & (mz >= 45) & (intensity > 0)
        precursor = row.get("precursor_mz")
        if precursor is not None and np.isfinite(precursor):
            retained &= mz < precursor - 0.5
        for value, strength in zip(mz[retained], intensity[retained], strict=True):
            mode = row["ionization_mode"]
            adduct = row["adduct"]
            peaks[(round(value * 50), mode, adduct)].append((value, strength))
    strongest = sorted(peaks.items(), key=lambda item: max(value[1] for value in item[1]), reverse=True)[:count]
    fragments = []
    for (_, mode, adduct), readings in strongest:
        proton = -PROTON if mode == "negative" or (adduct or "").endswith("-") else PROTON
        fragments.append((float(np.median([value[0] for value in readings])),
                          math.sqrt(max(x[1] for x in readings)), (proton, ADDUCT_MASS.get(adduct, proton))))
    return fragments


@lru_cache(maxsize=48)
def _fragment_heavy_masses(formula):
    counts = parse_formula(formula)
    if math.prod(count + 1 for atom, count in counts.items() if atom != "H") > 240000:
        return None
    masses = np.zeros(1)
    for atom, count in counts.items():
        if atom != "H":
            masses = (masses[:, None] + np.arange(count + 1) * atom_mass(atom)).ravel()
    return masses


def _fragment_score(formula, peaks):
    masses = _fragment_heavy_masses(formula)
    if masses is None or not peaks:
        return 0.0
    maximum = parse_formula(formula).get("H", 0)
    hydrogen_mass = atom_mass("H")
    matched = 0.0
    for mz, intensity, shifts in peaks:
        for shift in dict.fromkeys(shifts):
            missing = mz - shift - masses
            added = np.clip(np.rint(missing / hydrogen_mass), 0, maximum)
            if np.min(np.abs(missing - added * hydrogen_mass)) <= max(0.004, mz * 20e-6):
                matched += intensity
                break
    return matched / sum(intensity for _, intensity, _ in peaks)


def infer_formulas(rows, catalogue, limit, *, external_index=None):
    by_adduct = defaultdict(list)
    estimated = []
    for row in rows:
        mz = row["precursor_mz"]
        adduct = row["adduct"]
        if mz is None or not np.isfinite(mz) or mz <= 2:
            continue
        if adduct in ADDUCT_MASS:
            by_adduct[adduct].append(mz - ADDUCT_MASS[adduct])
        else:
            negative = row.get("ionization_mode") == "negative" or (adduct or "").endswith("-")
            estimated.append(mz + PROTON if negative else mz - PROTON)
    neutral = np.asarray([np.median(values) for values in by_adduct.values()] or estimated)
    neutral = neutral[neutral > 0]
    frequencies, catalogue_masses, catalogue_formulas = catalogue
    if not neutral.size:
        frequent = sorted(frequencies, key=lambda formula: (-frequencies[formula], formula))[:limit]
        return {"neutral_mass": None, "adduct_mass_span_ppm": None, "mass_matched_hypotheses": 0,
                "formula_candidates": [{"formula": formula, "score": 0.12 * math.log1p(min(5000, frequencies[formula]))
                                        / math.log1p(5000), "training_formula_readings": frequencies[formula],
                                        "mass_error_ppm": None, "peak_support": 0.0, "neutral_mass": formula_mass(formula)}
                                       for formula in frequent]}
    mass = float(np.median(neutral))
    formulas = set()
    uncertainty = float(np.ptp(neutral) / mass * 1e6)
    window = max(14, min(35, uncertainty))
    centers = [mass]
    if uncertainty > 20:
        centers.extend(float(value) for value in neutral if abs(value - mass) * 1e6 / mass > 12)
    for center in centers:
        tolerance = center * window * 1e-6
        lo, hi = np.searchsorted(catalogue_masses, [center - tolerance, center + tolerance])
        formulas.update(catalogue_formulas[lo:hi])
        formulas.update(enumerate_formulas(center, window))
    if len(formulas) < limit:
        formulas.update(enumerate_formulas(mass, 50))
    if len(formulas) < limit:
        nearest = np.argsort(np.abs(catalogue_masses - mass))[:limit]
        formulas.update(catalogue_formulas[position] for position in nearest)

    def mass_and_prior(formula):
        ppm = float(np.median(abs(formula_mass(formula) - neutral) / neutral) * 1e6)
        closest = float(np.min(abs(formula_mass(formula) - neutral) / neutral) * 1e6)
        likelihood = 0.75 * math.exp(-min(ppm / 12, 60)) + 0.25 * math.exp(-min(closest / 8, 60))
        prior = math.log1p(min(5000, frequencies[formula])) / math.log1p(5000)
        return ppm, likelihood, prior

    stats = {formula: mass_and_prior(formula) for formula in formulas}
    top = sorted(stats, key=lambda formula: (-(stats[formula][1] + 0.15 * stats[formula][2]), formula))[:40]
    peaks = _fragments(rows)
    selected = []
    for formula in top:
        error, likelihood, prior = stats[formula]
        support = _fragment_score(formula, peaks)
        score = 0.46 * likelihood + 0.42 * support + 0.12 * prior
        selected.append({"formula": formula, "score": score, "mass_error_ppm": error, "peak_support": support,
                         "training_formula_readings": frequencies[formula], "neutral_mass": formula_mass(formula)})
    selected.sort(key=lambda item: (-item["score"], item["mass_error_ppm"], item["formula"]))
    candidates = selected[:limit]
    if external_index is not None:
        additional = {formula for center in centers for formula in external_index.near(center, window)}
        additional.difference_update(item["formula"] for item in candidates)
        external_stats = {formula: mass_and_prior(formula) for formula in additional if supports_formula(formula)}
        external_ranked = sorted(external_stats, key=lambda formula: (-external_stats[formula][1], formula))[:8]
        for formula in external_ranked:
            error, likelihood, _ = external_stats[formula]
            support = _fragment_score(formula, peaks)
            candidates.append({"formula": formula, "score": 0.46 * likelihood + 0.42 * support,
                               "mass_error_ppm": error, "peak_support": support, "training_formula_readings": frequencies[formula],
                               "neutral_mass": formula_mass(formula), "external_proposal": True})
    return {"neutral_mass": mass, "adduct_mass_span_ppm": uncertainty, "formula_candidates": candidates,
            "mass_matched_hypotheses": len(formulas)}

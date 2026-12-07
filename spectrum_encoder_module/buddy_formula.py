"""Apply the offline BUDDY formula ranker to CASMI readings."""

from collections import Counter
from hashlib import file_digest
from importlib import metadata
from pathlib import Path
import re
import site

import numpy as np

from SMILES_decoder_module.generate import supports_formula
from .casmi_formula import ELECTRON, format_formula, formula_mass, infer_formulas, parse_formula


TOOLS = Path(__file__).resolve().parent / "artifacts" / "pretrained_tools"
DEFAULT_BUDDY_DATA = TOOLS / "buddy_data"
ADDUCT_CHARGE = re.compile(r"\](\d*)([+-])$")


def model_files(data_dir):
    deps = TOOLS / "deps"
    if deps.is_dir():
        site.addsitedir(str(deps))
    try:
        from msbuddy.load import get_data_files
    except ImportError as error:
        raise RuntimeError("Install msbuddy and its inference dependencies to use BUDDY.") from error
    paths = {name: item["path"] for name, item in get_data_files(data_dir).items() if item["exists"]}
    missing = {"common_db", "formula_db", "ml_model"} - paths.keys()
    if missing:
        raise FileNotFoundError(f"BUDDY assets missing from {data_dir}: {', '.join(sorted(missing))}. "
                                "Use msbuddy.download_data to install the published weights.")
    return paths


def model_identity(data_dir):
    checksums = {}
    for name, path in model_files(data_dir).items():
        with path.open("rb") as stream:
            checksums[name] = file_digest(stream, "sha256").hexdigest()
    return dict(source="buddy", version=metadata.version("msbuddy"), assets_sha256=checksums,
                ms1_tolerance_ppm=15, ms2_tolerance_ppm=20, reading_aggregation="reciprocal_rank_v1")


def annotate(rows, data_dir):
    """Return supported formula lists and neutral precursor masses by input row."""
    model_files(data_dir)
    from msbuddy import MetaFeature, Msbuddy, MsbuddyConfig, Spectrum

    evidence = [dict(neutral_mass=None, formulas=[]) for _ in rows]
    queries = []
    for i, row in enumerate(rows):
        adduct = (row.get("adduct") or "").replace(" ", "")
        suffix = ADDUCT_CHARGE.search(adduct)
        if not suffix or not row.get("precursor_mz"):
            continue
        charge = (int(suffix[1] or 1)) * (-1 if suffix[2] == "-" else 1)
        mz = np.asarray(row.get("ms2_mzs"), dtype=float)
        intensity = np.asarray(row.get("ms2_normalized_intensities"), dtype=float)
        if mz.ndim != 1 or mz.shape != intensity.shape:
            continue
        valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        if not valid.any():
            continue
        try:
            query = MetaFeature(i, row["precursor_mz"], charge, adduct=adduct,
                                ms2=Spectrum(mz[valid], intensity[valid]),
                                instrument=row.get("instrument_type"), collision_energy=row.get("collision_energy_ev"),
                                collision_energy_unit="ev")
        except (TypeError, ValueError):
            continue
        ion = query.adduct
        if ion.string != adduct or ion.charge != charge:
            continue
        neutral = (abs(charge) * query.mz - ion.net_formula.mass + charge * ELECTRON) / ion.m
        if np.isfinite(neutral) and neutral > 0:
            evidence[i]["neutral_mass"] = float(neutral)
            queries.append(query)

    if not queries:
        return evidence
    engine = Msbuddy(MsbuddyConfig(data_dir=data_dir, ms1_tol=15, ms2_tol=20))
    engine.add_data(queries)
    engine.annotate_formula()
    if not engine.data:
        return evidence
    for result in engine.get_summary():
        formulas = {}
        for rank in range(1, 6):
            counts = parse_formula(result.get(f"formula_rank_{rank}"))
            if counts:
                formula = format_formula(counts)
                if supports_formula(formula):
                    formulas.setdefault(formula, rank)
        evidence[int(result["identifier"])]["formulas"] = list(formulas.items())
    return evidence


def infer_buddy_formulas(readings, evidence, catalogue, limit, primary_count):
    ranked_readings = [item for item in evidence if item["formulas"]]
    if not ranked_readings:
        result = infer_formulas(readings, catalogue, limit)
        result["formula_source"] = "heuristic_fallback"
        return result

    masses = np.array([item["neutral_mass"] for item in ranked_readings])
    median = float(np.median(masses))
    votes = Counter()
    support = Counter()
    for item in ranked_readings:
        for formula, rank in item["formulas"]:
            votes[formula] += 1 / rank
            support[formula] += 1
    candidates = []
    for formula, vote in votes.items():
        mass = formula_mass(formula)
        ppm = float(np.median(np.abs(masses - mass) / masses) * 1e6)
        candidates.append(dict(formula=formula, score=vote / len(ranked_readings), neutral_mass=mass,
                               mass_error_ppm=ppm, training_formula_readings=catalogue[0][formula],
                               buddy_supporting_readings=support[formula], formula_source="buddy"))
    candidates.sort(key=lambda item: (-item["score"], item["mass_error_ppm"], item["formula"]))
    if len(candidates) < primary_count:
        # Preserve BUDDY's order and retain the existing rescue candidates for the second decode pass.
        heuristic = infer_formulas(readings, catalogue, limit)
        max_fallback_score = candidates[-1]["score"]
        for item in heuristic["formula_candidates"]:
            if item["formula"] not in votes:
                if heuristic["neutral_mass"] is not None:
                    item["mass_error_ppm"] = float(np.median(
                        np.abs(masses - item["neutral_mass"]) / masses) * 1e6)
                item["score"] = min(item["score"], max_fallback_score)
                item["formula_source"] = "heuristic_fallback"
                candidates.append(item)
    return dict(neutral_mass=median, adduct_mass_span_ppm=float(np.ptp(masses) / median * 1e6),
                mass_matched_hypotheses=len(votes), formula_candidates=candidates[:limit],
                formula_source="buddy", buddy_usable_readings=len(ranked_readings))

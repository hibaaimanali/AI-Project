"""Benchmark pretrained BUDDY on the analog experiment's saved 100 molecules."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .casmi_fragment_data import canonical_formula
from .casmi_library_benchmark import DATA
from .finetune_data import _project_rows, write_json


ADDUCT_CHARGE = re.compile(r"\](\d*)([+-])$")


def main():
    from msbuddy import MetaFeature, Msbuddy, MsbuddyConfig, Spectrum

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("experiments/results/buddy_formula_smoke"))
    args = parser.parse_args()
    reports = Path("experiments/results")
    comparisons = {
        "standalone": "analog_fp_smoke",
        "mist": "analog_fp_smoke_shared_mist_formulas",
    }
    previous = {name: json.loads((reports / directory / "molecules.json").read_text())
                for name, directory in comparisons.items()}
    cohort = {row["source_row"]: row["truth_formula"] for row in previous["standalone"]}
    assert set(cohort) == {row["source_row"] for row in previous["mist"]}
    indices = np.asarray(sorted(cohort))
    columns = ["precursor_mz", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev",
               "ms2_mzs", "ms2_normalized_intensities"]
    rows = [row for table in _project_rows(DATA, indices, columns) for row in table.to_pylist()]
    entries = {}
    queries = []
    for index, row in zip(indices.tolist(), rows, strict=True):
        mz = np.asarray(row["ms2_mzs"], dtype=float)
        intensity = np.asarray(row["ms2_normalized_intensities"], dtype=float)
        precursor, adduct = row["precursor_mz"], row["adduct"]
        matched = ADDUCT_CHARGE.search(adduct or "")
        negative = matched.group(2) == "-" if matched else row["ionization_mode"] == "negative"
        charge = (int(matched.group(1) or 1) if matched else 1) * (-1 if negative else 1)
        valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        info = entries[index] = dict(source_row=index, truth=cohort[index], adduct=adduct, formulas=[])
        try:
            query = MetaFeature(index, precursor, charge, adduct=adduct or "auto",
                                ms2=Spectrum(mz[valid], intensity[valid]) if valid.any() else None,
                                instrument=row["instrument_type"], collision_energy=row["collision_energy_ev"],
                                collision_energy_unit="ev")
        except (TypeError, ValueError) as error:
            info["skipped"] = str(error)
            continue
        queries.append(query)
        info["effective_adduct"] = query.adduct.string
    engine = Msbuddy(MsbuddyConfig(data_dir=args.data_dir, ms1_tol=15, ms2_tol=20))
    engine.add_data(queries)
    engine.annotate_formula()
    for result in engine.get_summary():
        entry = entries[int(result["identifier"])]
        entry["formulas"] = list(dict.fromkeys(canonical_formula(formula) for slot in range(1, 6)
                                              if (formula := result.get(f"formula_rank_{slot}"))
                                              and formula not in {"NA", "None"}))
    hypotheses = {name: {row["source_row"]: row["formulas"] for row in records} for name, records in previous.items()}
    hypotheses["buddy"] = {index: row["formulas"] for index, row in entries.items()}
    scores = {}
    for method, method_formulas in hypotheses.items():
        ranks = [next((i for i, prediction in enumerate(method_formulas[index][:3], 1)
                       if prediction == truth), 0) for index, truth in cohort.items()]
        scores[method] = dict(with_formulas=sum(bool(formulas) for formulas in method_formulas.values()),
                              correct_at_1=ranks.count(1), correct_at_3=sum(rank > 0 for rank in ranks),
                              mrr_at_3=sum(1 / rank for rank in ranks if rank) / len(ranks))
    args.report.mkdir(parents=True, exist_ok=True)
    summary = dict(spectra=len(cohort), annotated_inputs=len(queries), scores=scores)
    write_json(args.report / "summary.json", summary)
    write_json(args.report / "molecules.json", list(entries.values()))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

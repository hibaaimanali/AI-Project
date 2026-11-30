import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from spectrum_encoder_module import mist_encoder as ext
from spectrum_encoder_module.data import FORMULA_COLUMN, PEAK_COLUMNS


def row(adduct, root, mzs, precursor_mz):
    return {
        "adduct": adduct,
        FORMULA_COLUMN: root,
        PEAK_COLUMNS[0]: mzs,
        PEAK_COLUMNS[1]: [1 / (i + 1) for i in range(len(mzs))],
        "precursor_mz": precursor_mz,
        "instrument_type": "timsTOF",
    }


def exact_mass(smiles):
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))


def chemistry_checks():
    tests = [
        ("C2H4O2", "C2H4O2", "CC(=O)O", "CC(=O)[O-]"),
        ("C6H12O6", "C6H12O6", "OCC1OC(O)C(O)C(O)C1O", "[O-]CC1OC(O)C(O)C(O)C1O"),
        ("C9H8O4", "C8H8O2", "O=C(O)C=Cc1ccc(O)c(O)c1", "C=Cc1ccc([O-])c(O)c1"),
        ("C9H8O4", "C7H6O3", "CC(=O)Oc1ccccc1C(=O)O", "O=C([O-])c1ccccc1O"),
    ]
    values = []
    for root, neutral, precursor, fragment in tests:
        mz = exact_mass(fragment)
        peak_row = row(ext.NEGATIVE_ADDUCT, root, [mz], exact_mass(precursor))
        feature, reason = ext.spectrum_to_mist(peak_row)
        assert reason is None, (root, neutral, mz, reason)
        assert ext.chem_utils.vec_to_formula(feature["form_vec"][0].numpy()) == neutral
        assert ext.chem_utils.vec_to_formula(feature["form_vec"][-1].numpy()) == root
        assert feature["ion_vec"].tolist() == [ext.NEGATIVE_ADDUCT_INDEX] * 2
        assert ext.spectrum_to_mist(peak_row, allow_negative=False)[1] == "unsupported_adduct"
        theoretical_mz = ext.chem_utils.formula_mass(neutral) + ext.DEPROTONATION_MASS_SHIFT
        assert abs(theoretical_mz - mz) < 2e-7
        values.append({"precursor_formula": root, "neutral_fragment_formula": neutral,
                       "rdkit_anion_mz": mz, "assigned_theoretical_mz": theoretical_mz})
    assert ext.spectrum_to_mist(row(ext.NEGATIVE_ADDUCT, "C6", [71.0], 73.0))[1] == "no_assigned_fragments"
    assert ext.spectrum_to_mist(row("[M+Cl]-", "C6H12O6", [179.0561], 215.0))[1] == "unsupported_adduct"
    return values


def positive_check(original, peak_row):
    previous, previous_reason = original(peak_row)
    current, current_reason = ext.spectrum_to_mist(peak_row)
    assert current_reason == previous_reason, (peak_row["adduct"], current_reason, previous_reason)
    if current_reason is None:
        assert previous.keys() == current.keys()
        for key, value in current.items():
            assert value.dtype == previous[key].dtype and torch.equal(value, previous[key]), key
    return current, current_reason


def real_rows():
    data = Path("enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    columns = [FORMULA_COLUMN, *PEAK_COLUMNS, "adduct", "precursor_mz", "instrument_type", "ionization_mode"]
    with pq.ParquetFile(data) as source:
        selected = [
            row for group in range(source.num_row_groups)
            for row in next(source.iter_batches(row_groups=[group], columns=columns, batch_size=512)).to_pylist()
        ]
        total_rows = source.metadata.num_rows
        row_groups = source.num_row_groups
    random.Random(72).shuffle(selected)
    return selected, total_rows, row_groups


def check_predictions(positives, negatives):
    checkpoint = "mist_msg_noaug.ckpt"
    first = ext.INPUT_PROJECTION
    baseline = ext.MistEncoder(checkpoint, "cpu", allow_negative=False)
    expanded = ext.MistEncoder(checkpoint, "cpu")
    old = baseline.model.state_dict()
    new = expanded.model.state_dict()
    encoder = expanded.model.encoder
    added = 2 * encoder.formula_dim + encoder.num_types + ext.NEGATIVE_ADDUCT_INDEX
    assert old.keys() == new.keys()
    for key in old:
        if key != first:
            assert torch.equal(old[key], new[key]), key
    assert torch.equal(old[first][:, :added], new[first][:, :added])
    assert torch.equal(old[first][:, added:], new[first][:, added + 1:])
    assert torch.count_nonzero(new[first][:, added]) == 0
    assert expanded.parameter_count - baseline.parameter_count == old[first].shape[0]

    old_prob = baseline.predict(positives)
    new_prob = expanded.predict(positives)
    mixed_prob = expanded.predict([*positives, *negatives])
    np.testing.assert_allclose(new_prob, old_prob, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(mixed_prob[:len(positives)], old_prob, atol=1e-5, rtol=1e-5)
    assert np.isfinite(mixed_prob).all()
    assert np.all((mixed_prob >= 0) & (mixed_prob <= 1))

    weights = dict(new)
    returned = ext._extend_adduct_projection(baseline.model, weights)
    assert returned is weights
    baseline.model.load_state_dict(returned, strict=True)
    np.testing.assert_array_equal(baseline.predict(positives), new_prob)
    del baseline, old, weights, returned, new

    projection = encoder.intermediate_layer.input_layer.weight
    expanded.model.requires_grad_(False)
    projection.requires_grad_(True)
    expanded.model(ext.mist_batch([negatives[0]], "cpu"))[0].sum().backward()
    negative_gradient_norm = float(projection.grad[:, added].norm())
    assert np.isfinite(negative_gradient_norm) and negative_gradient_norm > 0
    return {
        "old_parameters": expanded.parameter_count - projection.shape[0],
        "new_parameters": expanded.parameter_count,
        "old_projection_in_features": projection.shape[1] - 1,
        "new_projection_in_features": projection.shape[1],
        "new_column": added,
        "compared_positive_spectra": len(positives),
        "mixed_negative_spectra": len(negatives),
        "max_abs_probability_difference_positive_batch": float(np.max(np.abs(new_prob - old_prob))),
        "max_abs_probability_difference_mixed_batch_positive_subset": float(np.max(np.abs(mixed_prob[:len(positives)] - old_prob))),
        "probability_parity_atol": 1e-5, "probability_parity_rtol": 1e-5,
        "new_column_gradient_norm": negative_gradient_norm,
    }


def main():
    torch.set_num_threads(4)
    source = subprocess.check_output(["git", "show", "HEAD:spectrum_encoder_module/mist_encoder.py"], text=True)
    module = {"__package__": "spectrum_encoder_module"}
    exec(compile(source, "HEAD:mist_encoder.py", "exec"), module)
    original = module["spectrum_to_mist"]
    checks = chemistry_checks()
    print("Independent RDKit chemistry checks passed.", flush=True)
    positives = []
    for ion in (*ext.chem_utils.ION_LST, *ext.ADDUCT_ALIASES):
        canonical = ext.ADDUCT_ALIASES.get(ion, ion)
        shift = ext.chem_utils.ion_to_mass[canonical]
        mzs = [ext.chem_utils.formula_mass(form) + shift for form in ("C5H10O5", "C3H6O3", "C2H4O2")]
        feature, reason = positive_check(original, row(ion, "C6H12O6", mzs, ext.chem_utils.formula_mass("C6H12O6") + shift))
        assert not reason, ion
        positives.append(feature)

    candidates, total_rows, row_groups = real_rows()
    adduct_counts = Counter(row["adduct"] for row in candidates)
    outcomes = defaultdict(Counter)
    negatives = []
    real_positives = []
    for peak_row in candidates:
        adduct = peak_row["adduct"]
        if adduct not in ext.SUPPORTED_ADDUCTS:
            continue
        limit = 200 if adduct == ext.NEGATIVE_ADDUCT else 24
        if sum(outcomes[adduct].values()) >= limit:
            continue
        if adduct == ext.NEGATIVE_ADDUCT:
            feature, reason = ext.spectrum_to_mist(peak_row)
            if not reason and len(negatives) < 16:
                negatives.append(feature)
        else:
            feature, reason = positive_check(original, peak_row)
            if not reason and len(real_positives) < 16:
                real_positives.append(feature)
        outcomes[adduct][reason or "usable"] += 1
    assert len(negatives) == 16
    assert len(real_positives) == 16

    print(f"Real CASMI checks passed: {dict(outcomes)}", flush=True)
    model_report = check_predictions([*positives, *real_positives], negatives)
    report = {
        "deprotonation_mass_shift_da": ext.DEPROTONATION_MASS_SHIFT,
        "known_chemistry": checks,
        "hydrogen_free_formula_rejected": True,
        "unsupported_negative_adduct_rejected": "[M+Cl]-",
        "synthetic_positive_exact_feature_checks": len(positives),
        "released_reference": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sampling": {"parquet_total_rows": total_rows, "group_count": row_groups,
                     "selected_per_group": 512, "candidate_rows": len(candidates), "seed": 72,
                     "adduct_counts": dict(adduct_counts), "checked_outcomes": dict(outcomes)},
        "model": model_report,
    }
    output = Path(__file__).with_name("mist_deprotonation_checks.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(model_report, indent=2), flush=True)


if __name__ == "__main__":
    main()

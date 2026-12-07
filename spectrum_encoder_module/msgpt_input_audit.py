"""Audit the fingerprint and formula evidence supplied to MS-GPT."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .encoder_validation import fingerprint_report
from .finetune_data import write_json
from .peak_group_data import SEED, sources
from .peak_group_mist import HINT_SIZE, calibrate, load_model, precision


@torch.inference_mode()
def predictions(model, source, indices):
    probabilities, targets = [], []
    for start in range(0, len(indices), 16):
        batch = source.batch(indices[start:start + 16], "cuda")
        mz = batch["inputs"][0]
        hints = torch.zeros((*mz.shape, 2, HINT_SIZE), device=mz.device)
        with precision():
            values, _, _, _ = model((*batch["inputs"], hints), batch["counts"], batch["features"])
        probabilities.append(values.float().cpu().numpy())
        targets.append(batch["fingerprint"].bool().cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(targets)


def bit_counts(predicted, target):
    true_positive = (predicted & target).sum(axis=1)
    predicted_count, target_count = predicted.sum(axis=1), target.sum(axis=1)
    return {
        "tanimoto": float(np.mean(true_positive / np.maximum(1, (predicted | target).sum(axis=1)))),
        "precision": float(np.mean(true_positive / np.maximum(1, predicted_count))),
        "recall": float(np.mean(true_positive / np.maximum(1, target_count))),
        "mean_predicted_active": float(predicted_count.mean()),
        "mean_true_active": float(target_count.mean()),
        "mean_true_positive": float(true_positive.mean()),
        "mean_extra": float((predicted_count - true_positive).mean()),
        "mean_missing": float((target_count - true_positive).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("experiments/results")
    parser.add_argument("--reference", type=Path, default=base / "analog_fp_smoke_buddy_formulas" / "molecules.json")
    parser.add_argument("--output", type=Path, default=base / "msgpt_input_audit")
    args = parser.parse_args()
    rows = json.loads(args.reference.read_text())
    torch.set_num_threads(4)
    data = sources()
    model, default = load_model()
    model.eval()
    indices = np.array([row["position"] for row in rows])
    assert np.array_equal(data["test"].data["source_rows"][indices], [row["source_row"] for row in rows])
    test_probabilities, target = predictions(model, data["test"], indices)
    rng = np.random.default_rng(SEED)
    validation = rng.choice(len(data["validation"]), 512, replace=False)
    valid_probabilities, valid_target = predictions(model, data["validation"], validation)
    threshold = fingerprint_report(valid_probabilities, valid_target, np.zeros(len(validation)))["threshold"]
    density_threshold = calibrate(valid_probabilities, valid_target)[1]

    outputs = {"deployed": test_probabilities > default, "validation_tanimoto": test_probabilities >= threshold,
               "validation_density": test_probabilities > density_threshold}
    # The true number of active bits is a diagnostic for calibration, not an inference input.
    order = np.argsort(-test_probabilities, axis=1)
    fixed = np.zeros_like(target)
    np.put_along_axis(fixed, order, np.arange(target.shape[1])[None, :] < target.sum(1)[:, None], axis=1)
    outputs["true_count_diagnostic"] = fixed
    metrics = {name: bit_counts(bits, target) for name, bits in outputs.items()}

    statuses = {"formula_missing": 0, "no_formula_matched_structure": 0,
                "wrong_structure_only": 0, "exact_outside_top_25": 0, "exact_top_25": 0}
    for row in rows:
        rank = row["mist"]["rank"]
        if row["truth_formula"] not in row["formulas"]:
            statuses["formula_missing"] += 1
        elif not row["mist"]["candidates"]:
            statuses["no_formula_matched_structure"] += 1
        elif rank is None:
            statuses["wrong_structure_only"] += 1
        elif rank > 25:
            statuses["exact_outside_top_25"] += 1
        else:
            statuses["exact_top_25"] += 1

    formula_present = np.array([row["truth_formula"] in row["formulas"] for row in rows])
    generated_exact = np.array([row["mist"]["rank"] is not None for row in rows])
    by_match = {
        label: {"molecules": int(mask.sum()), **bit_counts(outputs["deployed"][mask], target[mask])}
        for label, mask in (("exact_generated", generated_exact),
                            ("correct_formula_structure_missed", formula_present & ~generated_exact))
        if mask.any()
    }
    result = dict(molecules=len(rows), thresholds=dict(deployed=default, validation_tanimoto=threshold,
                                                       validation_density=density_threshold),
                  fingerprints=metrics, fingerprints_by_outcome=by_match, structure_outcomes=statuses)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", result)
    np.savez_compressed(args.output / "fingerprints.npz", source_rows=[row["source_row"] for row in rows],
                        target=target, probabilities=test_probabilities, **outputs)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

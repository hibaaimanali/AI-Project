"""Validation-only threshold selection and reading-weighted fingerprint reports."""

import numpy as np
import torch

from .metrics import THRESHOLDS, fingerprint_metrics


CALIBRATION_THRESHOLDS = tuple(sorted(set(THRESHOLDS) | {0.025, 0.035, 0.06, 0.09, 0.125,
                                                        0.175, 0.25, 0.35, 0.4, 0.6, 0.8, 0.9}))


def fingerprint_report(probabilities, targets, adducts, *, threshold=None):
    if not len(targets) or not np.isfinite(probabilities).all():
        raise ValueError("Expected finite fingerprints for at least one usable spectrum")
    sweep = None
    if threshold is None:
        sweep = [{"threshold": value, **fingerprint_metrics(probabilities >= value, targets)}
                 for value in CALIBRATION_THRESHOLDS]
        threshold = max(sweep, key=lambda row: row["tanimoto"])["threshold"]
    binary = probabilities >= threshold
    adducts = np.asarray(adducts)
    per_adduct = {}
    for name in np.unique(adducts):
        selected = adducts == name
        per_adduct[str(name)] = {"spectra": int(selected.sum()),
                                 **fingerprint_metrics(binary[selected], targets[selected])}
    report = {"threshold": threshold, "spectra": len(targets),
              **fingerprint_metrics(binary, targets), "per_adduct": per_adduct}
    if sweep is not None:
        report["threshold_sweep"] = sweep
    return report


@torch.inference_mode()
def collect_predictions(model, records, batch_size, device, tensor_batch, *, autocast=True):
    model.eval()
    probabilities = np.empty((len(records), 4096), dtype=np.float32)
    targets = np.empty(probabilities.shape, dtype=bool)
    for start in range(0, len(records), batch_size):
        stop = min(start + batch_size, len(records))
        batch, target = tensor_batch(records, slice(start, stop), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and autocast):
            probability, _ = model(batch)
        probabilities[start:stop] = probability.float().cpu().numpy()
        targets[start:stop] = target.bool().cpu().numpy()
    return probabilities, targets

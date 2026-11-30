"""Blend raw peak and student predictions on readings accepted by both adapters."""

import numpy as np
import torch

from .expanded_encoder import RawEncoder
from .mist_encoder import MistEncoder, spectrum_to_mist
from .peak_bag_aux import load_peak_bag, predict_peak_bag


HYBRID_ARCHITECTURE = "mist_raw_student_hybrid"


class HybridEncoder:
    requires_checkpoint_threshold = True

    def __init__(self, payload, device):
        self.device = torch.device(device)
        self._expanded_payload = payload["expanded"]
        self._student_payload = payload["student"]
        self._auxiliary_payload = payload.get("peak_bag")
        self._raw = self._student = self._auxiliary = None
        self.preprocessing = self._expanded_payload["preprocessing"]
        self.weight = payload["blend"]["student_weight"]
        self.threshold = payload["blend"]["threshold"]
        raw_masked_threshold = self._expanded_payload["selection"]["validation_without_formula"]["threshold"]
        self.threshold_without_formula = payload["blend"].get("threshold_without_formula", raw_masked_threshold)
        self.auxiliary_weight = payload["blend"].get("auxiliary_weight", 0.0)
        self.auxiliary_weight_without_formula = payload["blend"].get("auxiliary_weight_without_formula", 0.0)

    @property
    def raw(self):
        if self._raw is None:
            self._raw = RawEncoder(self._expanded_payload, self.device)
        return self._raw

    @property
    def student(self):
        if self._student is None:
            self._student = MistEncoder(None, self.device, payload=self._student_payload).materialize_for_inference()
        return self._student

    @property
    def auxiliary(self):
        if self._auxiliary is None and self._auxiliary_payload is not None:
            self._auxiliary = load_peak_bag(self._auxiliary_payload, self.device)
        return self._auxiliary

    @property
    def model(self):
        return self.raw.model

    @property
    def parameter_count(self):
        parameters = self.raw.parameter_count + self.student.parameter_count
        return parameters + (sum(value.numel() for value in self.auxiliary.parameters())
                             if self._auxiliary_payload is not None else 0)

    def featurize(self, row):
        from .raw_spectra import encode_row

        raw = encode_row(row, self.preprocessing)
        if raw is None:
            return None, "invalid_peaks"
        mist, _ = spectrum_to_mist(row) if raw["formula"].any() and self.weight else (None, None)
        return (raw, mist), None

    def threshold_for_feature(self, feature):
        return self.threshold if feature[0]["formula"].any() else self.threshold_without_formula

    def _predict_raw(self, features):
        if self._auxiliary_payload is None:
            return self.raw.predict(features)
        formula = np.asarray([feature["formula"].any() for feature in features], dtype=bool)
        weights = np.where(formula, self.auxiliary_weight, self.auxiliary_weight_without_formula).astype(np.float32)
        probabilities = np.zeros((len(features), 4096), dtype=np.float32)
        raw_indices = np.flatnonzero(weights < 1)
        if len(raw_indices):
            raw = self.raw.predict([features[index] for index in raw_indices])
            probabilities[raw_indices] = (1 - weights[raw_indices, None]) * raw
        auxiliary_indices = np.flatnonzero(weights > 0)
        if len(auxiliary_indices):
            auxiliary = predict_peak_bag(self.auxiliary, [features[index] for index in auxiliary_indices], self.device)
            probabilities[auxiliary_indices] += weights[auxiliary_indices, None] * auxiliary
        return probabilities

    def predict(self, features):
        if self.weight == 1:
            probabilities = np.empty((len(features), 4096), dtype=np.float32)
            unsupported = [(index, raw) for index, (raw, mist) in enumerate(features) if mist is None]
            if unsupported:
                indices, rows = zip(*unsupported, strict=True)
                probabilities[np.asarray(indices)] = self._predict_raw(rows)
        else:
            probabilities = self._predict_raw([raw for raw, _ in features])
        supported = [(index, mist) for index, (_, mist) in enumerate(features) if mist is not None]
        if supported:
            indices, rows = zip(*supported, strict=True)
            indices = np.asarray(indices)
            from_student = self.student.predict(rows)
            probabilities[indices] = (from_student if self.weight == 1 else
                                      (1 - self.weight) * probabilities[indices] + self.weight * from_student)
        return probabilities

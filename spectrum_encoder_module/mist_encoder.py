"""Adapt CASMI peak arrays to the Coley Group MIST inference model."""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from mist.data.featurizers import PeakFormula, _heavy_formula_space, assign_subformulae
from mist.models.scaled_mist import ScaledMIST
from mist.utils import chem_utils

from SMILES_decoder_module.fingerprint import FP_BITS
from .data import FORMULA_COLUMN, PEAK_COLUMNS


MAX_ASSIGNMENT_PEAKS = 60
MAX_MODEL_FRAGMENTS = 10
SUBFORMULA_PPM = 20.0
ADDUCT_ALIASES = {"[M+NH4]+": "[M+H3N+H]+"}
NEGATIVE_ADDUCT = "[M-H]-"
# The released one-hot includes an unused final class. Keep its position intact.
NEGATIVE_ADDUCT_INDEX = len(chem_utils.ION_LST) + 1
DEPROTONATION_MASS_SHIFT = chem_utils.ELECTRON_MASS - chem_utils.ELEMENT_TO_MASS["H"]
SUPPORTED_ADDUCTS = frozenset((*chem_utils.ION_LST, *ADDUCT_ALIASES, NEGATIVE_ADDUCT))
INPUT_PROJECTION = "encoder.intermediate_layer.input_layer.weight"


def _deprotonated_fragments(formula, mzs, intensities):
    """Match singly charged fragments using their neutral subformulas."""
    heavy, heavy_masses, max_h = _heavy_formula_space(formula)
    # A neutral subformula needs at least one H to lose a proton.
    can_deprotonate = max_h >= 1
    if not can_deprotonate.any():
        return []
    heavy = heavy[can_deprotonate]
    heavy_masses = heavy_masses[can_deprotonate]
    max_h = max_h[can_deprotonate]
    hydrogen_index = chem_utils.element_to_ind["H"]
    hydrogen_mass = chem_utils.ELEMENT_TO_MASS["H"]
    fragments = []
    for mz, intensity in zip(mzs, intensities, strict=True):
        ideal_h = (mz - DEPROTONATION_MASS_SHIFT - heavy_masses) / hydrogen_mass
        hydrogen_counts = np.clip(np.floor(ideal_h + 0.5).astype(np.int32), 1, max_h)
        represented = heavy_masses + hydrogen_counts * hydrogen_mass + DEPROTONATION_MASS_SHIFT
        errors = np.abs(mz - represented)
        best = int(np.argmin(errors))
        if errors[best] / max(mz, 200.0) * 1e6 < SUBFORMULA_PPM:
            neutral = heavy[best].copy()
            neutral[hydrogen_index] = hydrogen_counts[best]
            fragments.append((neutral, intensity))
            if len(fragments) == MAX_MODEL_FRAGMENTS:
                break
    return fragments


def spectrum_to_mist(row, *, allow_negative=True):
    """Return MIST tensors and a skip reason when preprocessing cannot produce them."""
    adduct = row.get("adduct")
    adduct = ADDUCT_ALIASES.get(adduct, adduct)
    deprotonated = allow_negative and adduct == NEGATIVE_ADDUCT
    if not deprotonated and adduct not in chem_utils.ion_to_idx:
        return None, "unsupported_adduct"

    formula = row.get(FORMULA_COLUMN)
    try:
        precursor = chem_utils.formula_to_dense(formula or "")
    except ValueError:
        return None, "unsupported_formula"
    if not precursor.any():
        return None, "unsupported_formula"

    mzs, intensities = (np.asarray(row[column], dtype=np.float64) for column in PEAK_COLUMNS)
    if mzs.ndim != 1 or mzs.shape != intensities.shape:
        return None, "invalid_peaks"
    keep = np.isfinite(mzs) & (mzs > 0) & np.isfinite(intensities) & (intensities > 0)
    precursor_mz = row.get("precursor_mz")
    if precursor_mz is not None and np.isfinite(precursor_mz) and precursor_mz > 0:
        keep &= mzs <= precursor_mz + 1
    mzs, intensities = mzs[keep], intensities[keep]
    if not len(mzs):
        return None, "invalid_peaks"

    order = np.argsort(-intensities, kind="stable")[:MAX_ASSIGNMENT_PEAKS]
    intensities = np.sqrt(intensities[order] / intensities[order[0]])
    keep = intensities > 0.001
    mzs, intensities = mzs[order][keep], intensities[keep]
    if deprotonated:
        ion_index = NEGATIVE_ADDUCT_INDEX
        fragments = _deprotonated_fragments(formula, mzs, intensities)
    else:
        ion_index = chem_utils.get_ion_idx(adduct)
        assigned = assign_subformulae({
            "cand_form": formula,
            "cand_ion": adduct,
            "output_tbl": {"mz": mzs, "ms2_inten": intensities},
        }, SUBFORMULA_PPM)["output_tbl"]
        if assigned is None:
            return None, "no_assigned_fragments"
        assigned_fragments = [
            (fragment, intensity)
            for fragment, intensity in zip(assigned["formula"], assigned["ms2_inten"], strict=True)
            if fragment
        ][:MAX_MODEL_FRAGMENTS]
        fragments = [
            (chem_utils.formula_to_dense(fragment), intensity)
            for fragment, intensity in assigned_fragments
        ]
    if not fragments:
        return None, "no_assigned_fragments"

    forms = [fragment for fragment, _ in fragments]
    forms.append(precursor)
    types = [PeakFormula.PEAK_TYPES["fragment"]] * len(fragments) + [PeakFormula.PEAK_TYPES["cls"]]
    instrument = row.get("instrument_type")
    if instrument == "timsTOF":
        instrument = "QTOF"
    return {
        "form_vec": torch.from_numpy(np.asarray(forms, dtype=np.float32)),
        "ion_vec": torch.full((len(forms),), ion_index, dtype=torch.long),
        "intens": torch.tensor([value for _, value in fragments] + [1.0], dtype=torch.float32),
        "types": torch.tensor(types),
        "num_peaks": torch.tensor(len(forms)),
        "instruments": torch.tensor(chem_utils.get_instr_idx(instrument)),
    }, None


def mist_batch(features, device):
    batch = {
        name: pad_sequence([row[name] for row in features], batch_first=True)
        for name in ("form_vec", "ion_vec", "intens", "types")
    }
    for name in ("num_peaks", "instruments"):
        batch[name] = torch.stack([row[name] for row in features])
    return {name: value.to(device) for name, value in batch.items()}


def _extend_adduct_projection(model, weights):
    encoder = model.encoder
    projection = encoder.intermediate_layer.input_layer
    if encoder.adduct_dim != NEGATIVE_ADDUCT_INDEX:
        raise ValueError("Unexpected MIST adduct layout")
    encoder.adduct_dim += 1
    encoder.input_dim += 1
    encoder.intermediate_layer.input_layer = torch.nn.Linear(
        encoder.input_dim, projection.out_features,
    )

    weight = weights[INPUT_PROJECTION]
    if weight.shape == projection.weight.shape:
        # The adduct block is followed by intensity and instrument features.
        column = 2 * encoder.formula_dim + encoder.num_types + NEGATIVE_ADDUCT_INDEX
        weights = weights.copy()
        weights[INPUT_PROJECTION] = torch.cat(
            (weight[:, :column], weight.new_zeros((weight.shape[0], 1)), weight[:, column:]),
            dim=1,
        )
    return weights


class MistEncoder:
    def __init__(self, checkpoint, device, *, allow_negative=True, payload=None):
        released = (torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
                    if payload is None else payload)
        if "ema_model" not in released or "model" not in released.get("config", {}):
            raise ValueError("Expected a Coley Group MIST checkpoint with model config and EMA weights")
        model = ScaledMIST(**released["config"]["model"])
        feedforward_size = released["config"]["model"].get("feedforward_size")
        if feedforward_size is not None:
            resize_feedforward(model, feedforward_size)
        shared_linears = released["config"]["model"].get("shared_linears")
        if shared_linears:
            from .shared_linear import install_shared_linears
            install_shared_linears(model, shared_linears)
        weights = released["ema_model"]
        if allow_negative:
            weights = _extend_adduct_projection(model, weights)
        model.load_state_dict(weights, strict=True)
        self.model = model.to(device).eval()
        self.device = device
        self.allow_negative = allow_negative
        self.parameter_count = sum(parameter.numel() for parameter in model.parameters())
        self.shared_linears = shared_linears

    def featurize(self, row):
        return spectrum_to_mist(row, allow_negative=self.allow_negative)

    def materialize_for_inference(self):
        if self.shared_linears:
            from .shared_linear import materialize_shared_linears
            materialize_shared_linears(self.model)
        return self

    @torch.inference_mode()
    def predict(self, features):
        """Return one vector of fingerprint probabilities per featurized spectrum."""
        probabilities, _ = self.model(mist_batch(features, self.device))
        probabilities = probabilities.float().cpu().numpy()
        if probabilities.shape != (len(features), FP_BITS) or not np.isfinite(probabilities).all():
            raise RuntimeError("MIST returned invalid fingerprint predictions")
        return probabilities


def resize_feedforward(model, size):
    width = model.encoder.hidden_size
    for block in model.encoder.peak_attn_layers:
        block.linear1 = torch.nn.Linear(width, size)
        block.linear2 = torch.nn.Linear(size, width)

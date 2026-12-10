"""Measured peak adapters around the native MIST attention and unfolding blocks."""

import numpy as np
import torch
from torch import nn
from mist.models.scaled_mist import ScaledMIST

from SMILES_decoder_module.fingerprint import FP_BITS
from .data import clean_peaks
from .mist_encoder import resize_feedforward
from .shared_linear import SharedLinear, install_shared_linears


NATIVE_ARCHITECTURE = "native_mist_spectrum_only"
MAX_PEAKS = 48
EXPLICIT_PEAKS = 14
RESIDUAL_WIDTH = 448
RESIDUAL_BUDGET = 9_751_433
INPUT_DTYPE = np.dtype([("mz", np.float32, MAX_PEAKS), ("intensity", np.float16, MAX_PEAKS),
                        ("length", np.uint8)])


def feature_batch(rows, device):
    width = int(rows["length"].max())
    mz = rows["mz"][:, :width].copy(order="C")
    intensity = rows["intensity"][:, :width].astype(np.float32)
    mask = np.arange(width)[None, :] >= rows["length"][:, None]
    return tuple(torch.as_tensor(value, device=device) for value in (mz, intensity, mask))


def native_batch(cache, indices, device):
    rows = cache[indices]
    targets = np.unpackbits(rows["target"], axis=1).astype(np.float32)
    return feature_batch(rows, device), torch.as_tensor(targets, device=device)


class ZeroResidual(nn.Sequential):
    def __init__(self, input_width, output_width, inner_width):
        super().__init__(nn.LayerNorm(input_width), nn.Linear(input_width, inner_width), nn.GELU(),
                         nn.Linear(inner_width, output_width))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


class NativeSpectrumMist(nn.Module):
    def __init__(self, config, residual_width=0, backbone=None):
        super().__init__()
        if backbone is None:
            backbone = ScaledMIST(**config)
            if config.get("feedforward_size"):
                resize_feedforward(backbone, config["feedforward_size"])
            install_shared_linears(backbone, config.get("shared_linears", {}))
        encoder = backbone.encoder
        width = encoder.hidden_size
        self.blocks = encoder.peak_attn_layers
        self.pairwise_featurizer = encoder.pairwise_featurizer
        self.decoder = backbone.decoder
        # Keep the original pairwise projection. Its caller now describes observed mass gaps.
        self.mass_bins = nn.Embedding(4098, 48)
        self.peak_projection = nn.Sequential(nn.Linear(48 + 35, width), nn.GELU(), nn.LayerNorm(width))
        self.pairwise_adapter = nn.Sequential(nn.Linear(30, encoder.formula_dim), nn.LayerNorm(encoder.formula_dim))
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        self.summary_type = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.summary_type, std=0.02)
        self.register_buffer("peak_frequencies", 2 * torch.pi / torch.logspace(0, 3, 16), persistent=False)
        self.register_buffer("pair_frequencies", 2 * torch.pi / torch.logspace(0, 3, 12), persistent=False)
        self.attention_residuals = nn.ModuleList()
        self.unfolding_residuals = nn.ModuleList()
        if residual_width:
            attn = residual_width["attention"] if isinstance(residual_width, dict) else [residual_width] * len(self.blocks)
            unfolding = residual_width["unfolding"] if isinstance(residual_width, dict) else [residual_width] * len(self.decoder.output_dims)
            self.attention_residuals.extend(ZeroResidual(width, width, rank) for _, rank in zip(self.blocks, attn, strict=True))
            self.unfolding_residuals.extend(ZeroResidual(width, bits, rank)
                                             for bits, rank in zip(self.decoder.output_dims, unfolding, strict=True))
            if not isinstance(residual_width, dict) and self.parameter_breakdown()["added_residual_scalars"] > RESIDUAL_BUDGET:
                raise ValueError("Residual capacity exceeds the allocated learned scalar budget")

    def parameter_breakdown(self):
        def count(*modules):
            return sum(parameter.numel() for module in modules for parameter in module.parameters())

        inherited = (self.blocks, self.pairwise_featurizer, self.decoder)
        effective_dense_extra = sum(layer.assignments.numel() - layer.codebook.numel()
                                    for module in inherited for layer in module.modules() if isinstance(layer, SharedLinear))
        inherited_count = count(*inherited)
        adapters = count(self.mass_bins, self.peak_projection, self.pairwise_adapter) + self.cls.numel() + self.summary_type.numel()
        residuals = count(self.attention_residuals, self.unfolding_residuals)
        return {"inherited_active_scalars": inherited_count, "adapter_scalars": adapters,
                "added_residual_scalars": residuals, "stored_learned_scalars": inherited_count + adapters + residuals,
                "inherited_effective_dense_scalars": inherited_count + effective_dense_extra,
                "effective_dense_scalars": inherited_count + effective_dense_extra + adapters + residuals}

    def _project_peaks(self, mz, intensity):
        mz_phase = mz[..., None] * self.peak_frequencies
        scalars = torch.stack((mz / 1000, intensity, intensity.square()), dim=-1)
        bins = self.mass_bins((mz * 2).long().clamp(0, self.mass_bins.num_embeddings - 1))
        return self.peak_projection(torch.cat((bins, mz_phase.sin(), mz_phase.cos(), scalars), dim=-1))

    def _spectral_tokens(self, mz, intensity, padding):
        return self._attention_inputs(mz, intensity, padding, self._project_peaks(mz, intensity),
                                      self.cls.expand(len(mz), -1, -1), EXPLICIT_PEAKS)

    def _attention_inputs(self, mz, intensity, padding, projected, cls, explicit_peaks):
        weights = intensity.masked_fill(padding, 0)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        summary = (projected * weights[..., None]).sum(dim=1, keepdim=True)
        width = min(explicit_peaks, mz.shape[1])
        tokens = torch.cat((cls, summary + self.summary_type, projected[:, :width]), dim=1)
        padding = nn.functional.pad(padding[:, :width], (2, 0), value=False)
        masses = nn.functional.pad(mz[:, :width], (2, 0))
        amplitudes = nn.functional.pad(intensity[:, :width], (2, 0))
        special = torch.arange(width + 2, device=mz.device) < 2
        left, right = special[None, :, None].expand(len(mz), -1, width + 2), special[None, None, :].expand(len(mz), width + 2, -1)
        delta = masses[..., None] - masses[:, None, :]
        delta = delta.masked_fill(left | right, 0)
        phase = delta[..., None] * self.pair_frequencies
        scalars = torch.stack((delta / 1000, delta.abs().log1p() / 10,
                               amplitudes[..., None] * amplitudes[:, None, :],
                               amplitudes[..., None] - amplitudes[:, None, :], left, right), dim=-1)
        pairwise = self.pairwise_featurizer(self.pairwise_adapter(torch.cat((phase.sin(), phase.cos(), scalars), dim=-1)))
        return tokens.transpose(0, 1), pairwise, padding

    def forward(self, batch, *, return_peaks=False, fingerprint_context=None):
        tokens, pairwise, padding = self._spectral_tokens(*batch)
        if fingerprint_context is not None:
            # Give the spectrum summary token the partial fingerprint before attention.
            tokens = tokens.clone()
            tokens[0] = tokens[0] + fingerprint_context
        for index, block in enumerate(self.blocks):
            tokens, pairwise = block(tokens, pairwise_features=pairwise, src_key_padding_mask=padding)
            if self.attention_residuals:
                tokens = tokens + self.attention_residuals[index](tokens)
        hidden = tokens[0]
        if not self.unfolding_residuals:
            predictions = self.decoder(hidden)
        else:
            prediction = (self.decoder.initial_predict[0](hidden) + self.unfolding_residuals[0](hidden)).sigmoid()
            predictions = [prediction]
            for index, (brick, gate) in enumerate(zip(self.decoder.predict_bricks, self.decoder.gate_bricks, strict=True), start=1):
                prediction = gate(hidden) * (brick[0](prediction) + self.unfolding_residuals[index](hidden)).sigmoid()
                predictions.append(prediction)
        details = {"intermediate_predictions": predictions[:-1], "summary": hidden}
        if return_peaks:
            details["peaks"] = tokens[2:].transpose(0, 1)
        return predictions[-1], details


class NativeSpectrumEncoder:
    requires_checkpoint_threshold = True

    def __init__(self, payload, device):
        self.device = torch.device(device)
        self.threshold = payload["selection"]["validation"]["threshold"]
        self.model = NativeSpectrumMist(payload["backbone_config"], payload["residual_width"])
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.to(self.device).eval()
        self.parameter_count = self.model.parameter_breakdown()["stored_learned_scalars"]

    def featurize(self, row):
        peaks = clean_peaks(row, MAX_PEAKS)
        if peaks is None:
            return None, "invalid_peaks"
        mz, intensity = peaks
        record = np.zeros(1, dtype=INPUT_DTYPE)[0]
        record["length"] = len(mz)
        record["mz"][:len(mz)] = mz
        record["intensity"][:len(mz)] = np.sqrt(intensity)
        return record, None

    def threshold_for_feature(self, feature):
        return self.threshold

    @torch.inference_mode()
    def predict(self, features):
        batch = feature_batch(np.asarray(list(features), dtype=INPUT_DTYPE), self.device)
        bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=bf16):
            probability, _ = self.model(batch)
        values = probability.float().cpu().numpy()
        if values.shape != (len(features), FP_BITS) or not np.isfinite(values).all():
            raise RuntimeError("Native spectrum encoder returned an invalid fingerprint")
        return values

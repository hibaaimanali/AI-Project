"""Raw peak encoder with a MIST-initialized spectrum backbone and fingerprint head."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mist.models.scaled_mist import ScaledMIST
from mist.utils import chem_utils

from SMILES_decoder_module.fingerprint import FP_BITS
from .mist_encoder import ADDUCT_ALIASES, MistEncoder, NEGATIVE_ADDUCT, NEGATIVE_ADDUCT_INDEX
from .raw_spectra import CATEGORIES, ELEMENTS, RAW_DTYPE, encode_row, raw_features_batch


EXPANDED_ARCHITECTURE = "mist_raw_peaks"
ADDITIONAL_LAYERS = 2
FORMULA_DROPOUT = 0.40


@torch.no_grad()
def prune_teacher(teacher, model_config, kept_layers, feedforward_size):
    student = deepcopy(teacher)
    layers = []
    for index in kept_layers:
        block = student.encoder.peak_attn_layers[index]
        incoming, outgoing = block.linear1, block.linear2
        salience = incoming.weight.float().norm(dim=1) * outgoing.weight.float().norm(dim=0)
        selected = salience.topk(feedforward_size).indices.sort().values
        factory = {"device": incoming.weight.device, "dtype": incoming.weight.dtype}
        block.linear1 = nn.Linear(incoming.in_features, feedforward_size, **factory)
        block.linear2 = nn.Linear(feedforward_size, outgoing.out_features, **factory)
        block.linear1.weight.copy_(incoming.weight[selected])
        block.linear1.bias.copy_(incoming.bias[selected])
        block.linear2.weight.copy_(outgoing.weight[:, selected])
        block.linear2.bias.copy_(outgoing.bias)
        layers.append(block)
    student.encoder.peak_attn_layers = nn.ModuleList(layers)
    config = {**model_config, "peak_attn_layers": len(layers), "feedforward_size": feedforward_size}
    return student, config


def _categorical_lookup(settings, category, convert, default):
    vocab = settings["vocab"][category]
    result = [default] * (max(vocab.values(), default=1) + 1)
    for name, index in vocab.items():
        result[index] = convert(name)
    return torch.tensor(result, dtype=torch.long)


def _mist_adduct(adduct):
    name = ADDUCT_ALIASES.get(adduct, adduct)
    return NEGATIVE_ADDUCT_INDEX if name == NEGATIVE_ADDUCT else chem_utils.ion_to_idx.get(name, len(chem_utils.ION_LST))


class ExpandedMIST(nn.Module):
    def __init__(self, student_config, preprocessing, student=None):
        super().__init__()
        warm_start = student is not None
        if student is None:
            student = ScaledMIST(**student_config)
            encoder = student.encoder
            encoder.adduct_dim += 1
            encoder.input_dim += 1
            encoder.intermediate_layer.input_layer = nn.Linear(encoder.input_dim, encoder.hidden_size)
        encoder = student.encoder
        width = encoder.hidden_size
        self.form_embedder = encoder.form_embedder_mod
        self.cls_projection = encoder.intermediate_layer
        self.decoder = student.decoder
        self.adduct_dim = encoder.adduct_dim
        self.instrument_dim = encoder.instr_dim
        self.use_instrument = encoder.embed_instrument
        self.instrument_embedder = encoder.instrument_embedder if self.use_instrument else None
        self.num_types = encoder.num_types
        self.cls_type = encoder.cls_type
        self.register_buffer("elements_mist", torch.tensor([ELEMENTS[x] for x in chem_utils.VALID_ELEMENTS]),
                             persistent=False)
        self.register_buffer("adduct_mist", _categorical_lookup(preprocessing, "adduct", _mist_adduct,
                                                               len(chem_utils.ION_LST)), persistent=False)
        self.register_buffer("instrument_mist", _categorical_lookup(preprocessing, "instrument_type",
                                                                    chem_utils.get_instr_idx,
                                                                    chem_utils.get_instr_idx(None)), persistent=False)
        self.register_buffer("frequencies", 2 * torch.pi / torch.logspace(0, 3, 16), persistent=False)
        self.categories = nn.ModuleList([
            nn.Embedding(max(preprocessing["vocab"][name].values(), default=1) + 1, 16)
            for name in CATEGORIES
        ])
        self.raw_projection = nn.Sequential(nn.Linear(68, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width))
        self.metadata = nn.Linear(4 + 16 * len(CATEGORIES) + len(ELEMENTS), width)
        nn.init.normal_(self.metadata.weight, std=0.002)
        nn.init.zeros_(self.metadata.bias)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, student_config["num_heads"], student_config["feedforward_size"],
                                       dropout=student_config["spectra_dropout"], batch_first=True)
            for _ in range(student_config["peak_attn_layers"] + ADDITIONAL_LAYERS)
        ])
        if warm_start:
            self._init_attention(encoder.peak_attn_layers)

    @torch.no_grad()
    def _init_attention(self, student_layers):
        for source, destination in zip(student_layers, self.blocks):
            state = source.state_dict()
            query_bias = state["self_attn.in_proj_bias"].clone()
            bias = state.pop("self_attn.bias_u")
            state.pop("self_attn.bias_v")
            query_bias[:bias.numel()] += bias.flatten() * bias.shape[-1] ** 0.5
            state["self_attn.in_proj_bias"] = query_bias
            destination.load_state_dict(state, strict=True)
        for block in self.blocks[len(student_layers):]:
            nn.init.zeros_(block.self_attn.out_proj.weight)
            nn.init.zeros_(block.self_attn.out_proj.bias)
            nn.init.zeros_(block.linear2.weight)
            nn.init.zeros_(block.linear2.bias)

    def forward(self, batch):
        formula = batch["formula"]
        if self.training:
            keep_formula = torch.rand((len(formula), 1), device=formula.device) >= FORMULA_DROPOUT
            formula = formula * keep_formula
        numeric, categories = batch["numeric"], batch["categories"]
        mz, intensity = batch["mz"], batch["intensity"]
        loss_mass = (1000 * numeric[:, :1] - mz) * numeric[:, 1:2]
        frequencies = torch.cat((mz[..., None] * self.frequencies,
                                 loss_mass[..., None] * self.frequencies), dim=-1)
        scalar_features = torch.stack((mz / 1000, loss_mass / 1000, intensity, intensity.square()), dim=-1)
        peaks = self.raw_projection(torch.cat((frequencies.sin(), frequencies.cos(), scalar_features), dim=-1))
        mist_counts = formula.index_select(1, self.elements_mist).clamp_max(self.form_embedder.MAX_COUNT_INT)
        embedded = self.form_embedder(mist_counts.unsqueeze(1)).squeeze(1)
        adduct = F.one_hot(self.adduct_mist[categories[:, 0]], self.adduct_dim)
        kind = formula.new_zeros((len(formula), self.num_types))
        kind[:, self.cls_type] = 1
        instrument = self.instrument_embedder[self.instrument_mist[categories[:, 2]]] if self.use_instrument else (
            formula.new_zeros((len(formula), self.instrument_dim)))
        precursor = self.cls_projection(torch.cat((embedded, torch.zeros_like(embedded), kind, adduct,
                                                   torch.ones_like(numeric[:, :1]), instrument), dim=-1))
        meta = self.metadata(torch.cat((numeric, *(layer(categories[:, i]) for i, layer in enumerate(self.categories)),
                                        formula.log1p()), dim=-1))
        tokens = torch.cat(((precursor + meta).unsqueeze(1), peaks), dim=1)
        padding = F.pad(batch["padding"], (1, 0), value=False)
        for block in self.blocks:
            tokens = block(tokens, src_key_padding_mask=padding)
        probabilities = self.decoder(tokens[:, 0])
        return probabilities[-1], {"intermediate_predictions": probabilities[:-1]}


class RawEncoder:
    def __init__(self, payload, device):
        self.device = torch.device(device)
        self.preprocessing = payload["preprocessing"]
        self.threshold = payload["selection"]["validation"]["threshold"]
        self.threshold_without_formula = payload["selection"]["validation_without_formula"]["threshold"]
        self.model = ExpandedMIST(payload["student_config"], self.preprocessing)
        self.model.load_state_dict(payload["ema_model"], strict=True)
        self.model.to(self.device).eval()
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())

    def featurize(self, row):
        result = encode_row(row, self.preprocessing)
        return (None, "invalid_peaks") if result is None else (result, None)

    def threshold_for_feature(self, feature):
        return self.threshold if feature["formula"].any() else self.threshold_without_formula

    @torch.inference_mode()
    def predict(self, features):
        cache = np.asarray(list(features), dtype=RAW_DTYPE)
        batch = raw_features_batch(cache, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            probabilities, _ = self.model(batch)
        result = probabilities.float().cpu().numpy()
        if result.shape != (len(features), FP_BITS) or not np.isfinite(result).all():
            raise RuntimeError("Raw peak encoder returned invalid probabilities")
        return result


def load_spectrum_encoder(checkpoint, device, *, allow_negative=True):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("architecture") == EXPANDED_ARCHITECTURE:
        return RawEncoder(payload, device)
    from .native_mist import NATIVE_ARCHITECTURE, NativeSpectrumEncoder
    if payload.get("architecture") == NATIVE_ARCHITECTURE:
        return NativeSpectrumEncoder(payload, device)
    from .hybrid_encoder import HYBRID_ARCHITECTURE, HybridEncoder
    if payload.get("architecture") == HYBRID_ARCHITECTURE:
        return HybridEncoder(payload, device)
    return MistEncoder(checkpoint, device, allow_negative=allow_negative, payload=payload).materialize_for_inference()

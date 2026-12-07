"""Low-rank feed-forward projections for MS-GPT checkpoints."""

import torch
from torch import nn


def feedforward_names(model):
    for index in range(len(model.transformer.h)):
        for projection in ("c_fc", "c_proj"):
            yield f"gpt2.transformer.h.{index}.mlp.{projection}"
    for index in model.cross_attn_layers:
        for projection in (0, 3):
            yield f"cross_attn_layers.{index}.ffn.{projection}"


def dimensions(module):
    if isinstance(module, nn.Linear):
        return module.in_features, module.out_features
    return module.weight.shape


class FactorizedLinear(nn.Sequential):
    def __init__(self, inputs, outputs, rank, *, device=None, dtype=None):
        super().__init__(
            nn.Linear(inputs, rank, bias=False, device=device, dtype=dtype),
            nn.Linear(rank, outputs, device=device, dtype=dtype),
        )


@torch.no_grad()
def install_factors(model, rank, *, initialize=False):
    for name in feedforward_names(model):
        source = model.get_submodule(name)
        inputs, outputs = dimensions(source)
        if not 0 < rank < min(inputs, outputs):
            raise ValueError(f"Invalid factor rank {rank} for {name} ({inputs} to {outputs})")
        factor = FactorizedLinear(inputs, outputs, rank, device=source.weight.device, dtype=source.weight.dtype)
        if initialize:
            weight = source.weight.float()
            if not isinstance(source, nn.Linear):
                weight = weight.T
            if inputs <= outputs:
                eigenvalues, vectors = torch.linalg.eigh(weight.T @ weight)
                vectors = vectors[:, -rank:]
                scale = eigenvalues[-rank:].clamp_min(1e-12).sqrt().sqrt()
                factor[0].weight.copy_(vectors.T * scale[:, None])
                factor[1].weight.copy_((weight @ vectors) / scale)
            else:
                eigenvalues, vectors = torch.linalg.eigh(weight @ weight.T)
                vectors = vectors[:, -rank:]
                scale = eigenvalues[-rank:].clamp_min(1e-12).sqrt().sqrt()
                factor[0].weight.copy_((vectors.T @ weight) / scale[:, None])
                factor[1].weight.copy_(vectors * scale)
            factor[1].bias.copy_(source.bias)
        model.set_submodule(name, factor)
    return model

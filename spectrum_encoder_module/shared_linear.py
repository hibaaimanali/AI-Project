"""Linear weights represented by trainable row codebooks and fixed uint8 assignments."""

import torch
from torch import nn
from torch.nn import functional as F


class SharedLinear(nn.Module):
    def __init__(self, in_features, out_features, centers, *, bias=True, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.codebook = nn.Parameter(torch.empty((out_features, centers), device=device, dtype=dtype))
        self.register_buffer("assignments", torch.empty((out_features, in_features), device=device, dtype=torch.uint8))
        self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype)) if bias else None

    def dense_weight(self):
        return self.codebook.gather(1, self.assignments.long())

    def forward(self, inputs):
        return F.linear(inputs, self.dense_weight(), self.bias)

    @torch.no_grad()
    def materialize(self):
        linear = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None,
                           device=self.codebook.device, dtype=self.codebook.dtype)
        linear.weight.copy_(self.dense_weight())
        if self.bias is not None:
            linear.bias.copy_(self.bias)
        return linear.train(self.training)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear, centers, iterations=8, rows_per_block=128):
        if not 2 <= centers <= 256 or linear.in_features % centers:
            raise ValueError("Codebook size must be within [2, 256] and divide the input width")
        factory = {"device": linear.weight.device, "dtype": linear.weight.dtype}
        shared = cls(linear.in_features, linear.out_features, centers, bias=linear.bias is not None, **factory)
        for start in range(0, linear.out_features, rows_per_block):
            stop = min(start + rows_per_block, linear.out_features)
            weights = linear.weight[start:stop].float()
            means = weights.sort(dim=1).values.reshape(len(weights), centers, -1).mean(dim=2)
            for _ in range(iterations):
                boundary = ((means[:, :-1] + means[:, 1:]) * 0.5).contiguous()
                assignments = torch.searchsorted(boundary, weights.contiguous())
                sums = torch.zeros_like(means).scatter_add_(1, assignments, weights)
                counts = torch.zeros_like(means).scatter_add_(1, assignments, torch.ones_like(weights))
                means = torch.where(counts > 0, sums / counts.clamp_min(1), means)
            boundary = ((means[:, :-1] + means[:, 1:]) * 0.5).contiguous()
            shared.codebook[start:stop].copy_(means)
            shared.assignments[start:stop].copy_(torch.searchsorted(boundary, weights.contiguous()).to(torch.uint8))
        if shared.bias is not None:
            shared.bias.copy_(linear.bias)
        return shared.train(linear.training)


def install_shared_linears(model, configuration):
    for name, centers in configuration.items():
        linear = model.get_submodule(name)
        compression = SharedLinear(linear.in_features, linear.out_features, centers, bias=linear.bias is not None,
                                   device=linear.weight.device, dtype=linear.weight.dtype)
        model.set_submodule(name, compression, strict=True)


def materialize_shared_linears(model):
    compressed = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, SharedLinear)]
    for name, layer in compressed:
        model.set_submodule(name, layer.materialize(), strict=True)
    return model

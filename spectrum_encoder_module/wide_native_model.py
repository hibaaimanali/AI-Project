"""Widen the winning native MIST residual projections without changing their function."""

import torch
from mist.metrics import cosine_distance, fingerprint_loss
from torch.nn import functional as F

from .native_mist import NativeSpectrumMist


TARGET_SCALARS = 72_298_020
RANKS = {"attention": [2098, 2098, 2098, 2098], "unfolding": [2131, 2108, 2098, 2098, 2087]}
SUPERVISED = {"cosine_weight": 1.0, "tanimoto_weight": 0.30, "iterative_weight": 0.25}
POSITIVE_BCE = 6.0
BCE_WEIGHT = 0.35
FINGERPRINT_KD = 0.10
SUMMARY_KD = 0.03
BACKBONE_LR = 4e-5
ADAPTER_LR = 8e-5
MAX_UPDATE_GRADIENT_NORM = 128.0


class NonfiniteStep(RuntimeError):
    """Rejected numerical update with the optimizer and EMA still untouched."""

    def __init__(self, phase, value):
        super().__init__(f"Nonfinite {phase}: {value}")
        self.phase = phase
        self.value = value


def widen(checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = payload["backbone_config"]
    widened = NativeSpectrumMist(config, RANKS)
    previous = payload["model"]
    with torch.no_grad():
        state = widened.state_dict()
        if set(previous) != set(state):
            raise RuntimeError("Widening changed the set of retained native tensors")
        for name, target in state.items():
            source = previous[name]
            if target.shape == source.shape:
                target.copy_(source)
                continue
            if not name.startswith(("attention_residuals.", "unfolding_residuals.")):
                raise RuntimeError(f"Unexpected widened parameter: {name}")
            if name.endswith(".3.weight"):
                if torch.count_nonzero(target).item():
                    raise RuntimeError(f"New outgoing channels must start zero: {name}")
            elif not name.endswith((".1.weight", ".1.bias")):
                raise RuntimeError(f"Unexpected residual widening: {name}")
            target[tuple(slice(0, extent) for extent in source.shape)].copy_(source)
    if widened.parameter_breakdown()["stored_learned_scalars"] != TARGET_SCALARS:
        raise RuntimeError("Widened native MIST must match the original's stored scalar count")
    return widened.to(device), config


def rank_ledger(model):
    ledger = {"target_stored_learned_scalars": TARGET_SCALARS, **model.parameter_breakdown(), "layers": []}
    for label, blocks in (("Block 3 attention", model.attention_residuals), ("Block 4 unfolding", model.unfolding_residuals)):
        for index, block in enumerate(blocks):
            ledger["layers"].append({"block": label, "layer": index, "rank": block[1].out_features,
                                     "input_width": block[1].in_features, "output_width": block[3].out_features,
                                     "learned_scalars": sum(value.numel() for value in block.parameters())})
    ledger["difference_from_target"] = ledger["stored_learned_scalars"] - TARGET_SCALARS
    return ledger


def optimizer_for(model, device):
    backbone, new = [], []
    for name, parameter in model.named_parameters():
        (backbone if name.startswith(("blocks.", "decoder.", "pairwise_featurizer.")) else new).append(parameter)
    return torch.optim.AdamW([{"params": backbone, "lr": BACKBONE_LR, "base_lr": BACKBONE_LR},
                              {"params": new, "lr": ADAPTER_LR, "base_lr": ADAPTER_LR}],
                             weight_decay=1e-5, fused=device.type == "cuda")


def objective(probability, outputs, target, soft, summaries, kd_multiplier):
    prediction = probability.float()
    auxiliary = [value.float() for value in outputs["intermediate_predictions"]]
    loss, _ = fingerprint_loss(prediction, target, auxiliary, **SUPERVISED)
    logit = torch.logit(prediction.clamp(1e-6, 1 - 1e-6))
    bce_weights = 1 + (POSITIVE_BCE - 1) * target
    loss += BCE_WEIGHT * F.binary_cross_entropy_with_logits(logit, target, weight=bce_weights)
    if len(soft):
        soft_loss = cosine_distance(prediction[-len(soft):], soft).mean()
        summary_loss = cosine_distance(outputs["summary"][-len(soft):].float(), summaries).mean()
        loss += kd_multiplier * (FINGERPRINT_KD * soft_loss + SUMMARY_KD * summary_loss)
    return loss


def _microbatches(batch, pieces):
    inputs, target, soft, summaries = batch
    if pieces == 1:
        yield inputs, target, soft, summaries
        return
    paired_start = len(target) - len(soft)
    if paired_start % pieces or len(soft) % pieces:
        raise ValueError("Gradient accumulation needs equal primary and teacher groups")
    main, paired = paired_start // pieces, len(soft) // pieces
    for index in range(pieces):
        primary_slice = slice(index * main, (index + 1) * main)
        soft_slice = slice(index * paired, (index + 1) * paired)
        tail = slice(paired_start + soft_slice.start, paired_start + soft_slice.stop)
        yield (tuple(torch.cat((value[primary_slice], value[tail])) for value in inputs),
               torch.cat((target[primary_slice], target[tail])), soft[soft_slice], summaries[soft_slice])


def backward(model, forward, batch, kd_multiplier, device, *, fp32=False, microbatches=1):
    model.zero_grad(set_to_none=True)
    parameters = tuple(model.parameters())
    running = None
    for inputs, target, soft, summaries in _microbatches(batch, microbatches):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and not fp32):
            probability, outputs = forward(inputs)
        loss = objective(probability, outputs, target, soft, summaries, kd_multiplier) / microbatches
        if not torch.isfinite(loss):
            raise NonfiniteStep("loss", str(float(loss.detach())))
        loss.backward()
        running = loss.detach() if running is None else running + loss.detach()
    gradients = [param.grad for param in parameters if param.grad is not None]
    norm = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=False)
    if not torch.isfinite(norm):
        maxima = torch._foreach_norm(gradients, float("inf"))
        scale = torch.stack(maxima).max()
        if not torch.isfinite(scale) or scale == 0:
            raise NonfiniteStep("gradient elements", str(float(scale)))
        scaled = torch._foreach_div(gradients, scale)
        total = torch.nn.utils.get_total_norm(scaled, error_if_nonfinite=False)
        stable = float(scale) * float(total)
        raise NonfiniteStep("gradient overflow", f"rescaled L2 {stable:.6g}; maximum element {float(scale):.6g}")
    if norm > MAX_UPDATE_GRADIENT_NORM:
        raise NonfiniteStep("gradient guard", f"L2 {float(norm):.6g} exceeds {MAX_UPDATE_GRADIENT_NORM:g}")
    return running, norm


def step(model, forward, optimizer, batch, kd_multiplier, device, *, fp32=False, microbatches=1):
    loss, norm = backward(model, forward, batch, kd_multiplier, device, fp32=fp32, microbatches=microbatches)
    parameters = tuple(model.parameters())
    torch.nn.utils.clip_grads_with_norm_(parameters, 5, norm)
    optimizer.step()
    return loss


def choose_forward(model, mode):
    if mode == "full":
        return torch.compile(model, backend="inductor", dynamic=False)
    if mode in {"residuals", "residual_tail"}:
        if mode == "residual_tail":
            blocks = (*model.attention_residuals[-1:], *model.unfolding_residuals[-1:])
        else:
            blocks = (*model.attention_residuals, *model.unfolding_residuals)
        for block in blocks:
            block._wide_original_forward = block.forward
            block.forward = torch.compile(block.forward, backend="inductor", dynamic=False)
    return model

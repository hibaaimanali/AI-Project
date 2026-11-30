"""Log numerical faults and retry the same update in eager FP32."""

from collections import Counter
from contextlib import contextmanager
import json

import numpy as np
import torch

from .wide_native_model import NonfiniteStep, backward, step


REPEATED_WINDOW = 256
DOWNGRADE_AFTER_RECOVERIES = 3


@contextmanager
def _eager_fp32(model, *, highest_precision=True):
    swaps = []
    precision = torch.get_float32_matmul_precision()
    try:
        if highest_precision:
            torch.set_float32_matmul_precision("highest")
        for layer in model.modules():
            original = getattr(layer, "_wide_original_forward", None)
            if original is not None:
                swaps.append((layer, layer.forward))
                layer.forward = original
        yield model
    finally:
        for layer, compiled in swaps:
            layer.forward = compiled
        torch.set_float32_matmul_precision(precision)


def _diagnostics(model, batch, primary, paired, output, step_index, mode, phase):
    inputs, target, soft, summaries = batch
    tensors = {"mz": inputs[0], "intensity": inputs[1], "padding": inputs[2], "target": target,
               "teacher_probabilities": soft, "teacher_summaries": summaries}
    arrays = {name: value.detach().cpu().numpy() for name, value in tensors.items()}
    path = output / f"numeric_step_{step_index + 1}_{mode}.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays, primary_cache_indices=primary, paired_target_indices=paired)
    temporary.replace(path)
    bad = []
    for name, value in model.named_parameters():
        gradient = value.grad
        if gradient is None:
            continue
        count = int(torch.count_nonzero(~torch.isfinite(gradient)).item())
        if count:
            bad.append({"parameter": name, "nonfinite_values": count})
    groups = Counter(item["parameter"].split(".", 1)[0] for item in bad)
    return {"next_update": step_index + 1, "attempt": mode, "phase": phase, "batch": str(path),
            "nonfinite_gradients_by_group": groups, "nonfinite_gradient_parameters": bad,
            "nonfinite_inputs": {name: int(np.count_nonzero(~np.isfinite(value))) for name, value in arrays.items()},
            "primary_count": len(primary), "paired_count": len(paired)}


def gradient_audit(model, forward, batch, kd_multiplier, device):
    """Compare the next compiled gradient to its eager BF16 counterfactual before mutation."""
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device)

    def sampled_gradient():
        return torch.cat([weight.grad.flatten()[::max(1, weight.numel() // 32)].float()
                          for weight in model.parameters() if weight.grad is not None])

    try:
        first_loss, first_norm = backward(model, forward, batch, kd_multiplier, device)
        first = sampled_gradient()
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng, device)
        with _eager_fp32(model, highest_precision=False) as eager:
            # Keep BF16 for this counterfactual so the audit isolates compilation.
            second_loss, second_norm = backward(model, eager, batch, kd_multiplier, device)
        second = sampled_gradient()
        agreement = float(torch.nn.functional.cosine_similarity(first, second, dim=0))
        ratio = float(first_norm / second_norm.clamp_min(1e-12))
        loss_delta = float((first_loss - second_loss).abs())
        return {"passed": 0.85 <= ratio <= 1.15 and agreement >= 0.98 and loss_delta <= 0.03,
                "compiled_l2": float(first_norm), "eager_l2": float(second_norm),
                "sampled_gradient_cosine": agreement, "absolute_loss_delta": loss_delta}
    except NonfiniteStep as error:
        return {"passed": False, "error": str(error)}
    finally:
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng, device)


def safe_update(model, forward, optimizer, batch, kd_multiplier, device, *, state, output, index, primary, paired):
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device)

    def log(payload):
        with (output / "numeric_recovery.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload) + "\n")

    forced = state.get("force_eager_fp32", False)
    if not forced:
        try:
            return step(model, forward, optimizer, batch, kd_multiplier, device)
        except NonfiniteStep as error:
            log(_diagnostics(model, batch, primary, paired, output, index, "bf16", str(error)))
            print(f"Rejected BF16 update {index + 1:,}: {error}. Retrying the same batch in eager FP32.", flush=True)
        state["faults"] += 1
        state["recent"] = [value for value in state["recent"] if index - value < REPEATED_WINDOW] + [index]
        if len(state["recent"]) == 2:
            state["lr_scale"] *= 0.5
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
            log({"next_update": index + 1, "learning_rate_scale": state["lr_scale"], "reason": "two faults in 256 updates"})

    pieces = next((size for size in (4, 2) if len(primary) % size == 0 and len(paired) % size == 0), 1)
    with _eager_fp32(model) as eager:
        for count in dict.fromkeys((1, pieces)):
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng, device)
            try:
                loss = step(model, eager, optimizer, batch, kd_multiplier, device, fp32=True, microbatches=count)
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                log({"next_update": index + 1, "attempt": f"fp32_{count}", "error": "out_of_memory"})
            except NonfiniteStep as error:
                log(_diagnostics(model, batch, primary, paired, output, index, f"fp32_{count}", str(error)))
            else:
                if not forced:
                    state["recovered"] += 1
                    log({"next_update": index + 1, "recovered": True, "fp32_microbatches": count,
                         "learning_rate_scale": state["lr_scale"], "loss": float(loss)})
                    print(f"Recovered update {index + 1:,} in eager FP32 ({count} microbatch(es))", flush=True)
                    if len(state["recent"]) >= DOWNGRADE_AFTER_RECOVERIES:
                        state["force_eager_fp32"] = True
                        log({"next_update": index + 1, "mode": "eager_fp32", "reason": "repeated first-attempt faults"})
                        print("Switched subsequent updates to eager FP32 after repeated BF16 faults.", flush=True)
                return loss
    state["unrecovered_fp32"] = state.get("unrecovered_fp32", 0) + 1
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(gpu_rng, device)
    raise NonfiniteStep("eager FP32 recovery", f"all attempts failed for update {index + 1:,}")

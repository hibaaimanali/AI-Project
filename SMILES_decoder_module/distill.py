"""Distill MS-GPT token distributions and hidden states into low-rank FFNs."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from spectrum_encoder_module.finetune_data import write_json
from spectrum_encoder_module.finetune_mist import atomic_save
from spectrum_encoder_module.full_pipeline import _file_identity

from .cached_generation import _condition_token, _encode_compact_condition
from .factorized import dimensions, feedforward_names, install_factors
from .generate import MODEL_DIR, MSGPTDecoder


SEED = 42


def num_parameters(model):
    return sum(value.numel() for value in model.parameters())


def choose_rank(model, reduction):
    shapes = [dimensions(model.get_submodule(name)) for name in feedforward_names(model)]
    dense = sum(inputs * outputs for inputs, outputs in shapes)
    per_rank = sum(inputs + outputs for inputs, outputs in shapes)
    rank = int((dense - math.ceil(num_parameters(model) * reduction)) // per_rank)
    return min(rank // 8 * 8, min(min(shape) for shape in shapes) - 8)


def batches(data, batch_size, epoch=None):
    lengths = data["length"]
    rng = np.random.default_rng(SEED + (epoch or 0))
    order = rng.permutation(len(lengths)) if epoch is not None else np.arange(len(lengths))
    groups = []
    for start in range(0, len(order), batch_size * 32):
        group = order[start:start + batch_size * 32]
        group = group[np.argsort(lengths[group], kind="stable")]
        groups.extend(group[i:i + batch_size] for i in range(0, len(group), batch_size))
    if epoch is not None:
        rng.shuffle(groups)
    return groups


def batch_tensors(data, indices, device):
    lengths = data["length"][indices].astype(np.int64)
    width = int(lengths.max()) - 1
    tokens = torch.as_tensor(data["ids"][indices, :width + 1], dtype=torch.long, device=device)
    valid = torch.arange(width, device=device) < torch.as_tensor(lengths - 1, device=device)[:, None]
    targets = tokens[:, 1:].masked_fill(~valid, -100)
    fp = torch.as_tensor(np.unpackbits(data["fingerprint"][indices], axis=1), dtype=torch.float32, device=device)
    formula = torch.as_tensor(data["formula"][indices], device=device)
    return tokens[:, :-1], targets, valid, fp, formula


def decoder_forward(model, tokens, context, context_mask):
    positions = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
    hidden = model.transformer.wte(tokens) + model.transformer.wpe(positions)
    states = []
    for index, block in enumerate(model.transformer.h):
        # With right padding, causal attention excludes padding for every supervised token.
        hidden = block(hidden, use_cache=False)[0]
        key = str(index)
        if key in model.cross_attn_layers:
            layer = model.cross_attn_layers[key]
            attention = layer.cross_attn

            def project(projection):
                return projection(context).unflatten(-1, (attention.num_heads, attention.head_dim)).transpose(1, 2)

            hidden = _condition_token(layer, hidden, project(attention.k_proj), project(attention.v_proj),
                                      context_mask, fused_attention=True)
        states.append(hidden)
    return model.gpt2.lm_head(model.transformer.ln_f(hidden)), states


def batch_loss(student, teacher, tensors, device, *, distill, amp_dtype=torch.bfloat16):
    tokens, targets, valid, fp, formula = tensors
    with torch.no_grad():
        context, context_mask = _encode_compact_condition(teacher, fp, formula)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        with torch.no_grad():
            if distill:
                teacher_logits, teacher_states = decoder_forward(teacher, tokens, context, context_mask)
        logits, states = decoder_forward(student, tokens, context, context_mask)
    labels = targets.reshape(-1)
    hard = F.cross_entropy(logits.float().flatten(0, 1), labels)
    if not distill:
        return hard, (logits.argmax(-1) == targets).sum()
    temperature = 1.5
    soft = -(F.log_softmax(logits.float() / temperature, dim=-1)
             * F.softmax(teacher_logits.float() / temperature, dim=-1)).sum(dim=-1)
    soft = (soft * valid).sum() / valid.sum()
    mask = valid.unsqueeze(-1)
    feature_loss = []
    for current, expected in zip(states, teacher_states, strict=True):
        expected = expected.float()
        error = ((current.float() - expected).square() * mask).sum()
        energy = (expected.square() * mask).sum().clamp_min(1)
        feature_loss.append(error / energy)
    hidden = torch.stack(feature_loss).mean()
    return 0.25 * hard + 0.55 * temperature**2 * soft + 0.20 * hidden, hidden.detach()


@torch.no_grad()
def validate(model, teacher, data, order, device, amp_dtype):
    total = torch.zeros(3, device=device)
    for indices in order:
        tensors = batch_tensors(data, indices, device)
        loss, correct = batch_loss(model, teacher, tensors, device, distill=False, amp_dtype=amp_dtype)
        count = tensors[2].sum()
        total += torch.stack((loss * count, correct, count))
    loss, correct, count = total.tolist()
    return {"token_nll": loss / count, "next_token_accuracy": correct / count, "tokens": int(count)}


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    fp16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8
    amp_dtype = torch.float16 if fp16 else torch.bfloat16
    teacher = MSGPTDecoder(device.type, args.teacher).model.requires_grad_(False)
    config = yaml.safe_load((MODEL_DIR / "mlm_pretraining.yaml").read_text(encoding="utf-8"))["model"]
    student = deepcopy(teacher)
    rank = choose_rank(teacher, args.reduction)
    if rank < 1:
        raise ValueError(f"Feed-forward factorization cannot reach the requested reduction of {args.reduction:.2%}")

    out = args.output / f"reduce_{round(100 * args.reduction)}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, resume, result = (out / name for name in ("student.pt", "resume.pt", "training_report.json"))
    settings = {"teacher": _file_identity(args.teacher), "batch_size": args.batch_size, "epochs": args.epochs,
                "target_epoch_minutes": args.target_epoch_minutes, "amp_dtype": str(amp_dtype),
                "reduction": args.reduction, "seed": SEED, "rank": rank, "device": str(device),
                "caches": {name: _file_identity(args.output / f"{name}.npz") for name in ("train", "validation")}}
    state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True) if resume.exists() else None
    if state is not None and state["settings"] != settings:
        raise RuntimeError(f"Incompatible resume settings in {out}")
    install_factors(student, rank, initialize=state is None)
    torch.set_float32_matmul_precision("high")
    student.requires_grad_(True).eval()
    for module in (student.fp_encoder, student.formula_encoder, student.context_proj):
        module.requires_grad_(False)
    factor_ids = {id(p) for name in feedforward_names(student) for p in student.get_submodule(name).parameters()}
    factors, other = [], []
    for parameter in student.parameters():
        if parameter.requires_grad:
            (factors if id(parameter) in factor_ids else other).append(parameter)
    optimizer = torch.optim.AdamW([{"params": factors, "lr": 8e-5}, {"params": other, "lr": 1e-5}],
                                  fused=device.type == "cuda", weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    reduction = 1 - num_parameters(student) / num_parameters(teacher)
    if reduction < args.reduction:
        raise RuntimeError(f"The actual reduction {reduction:.2%} misses the {args.reduction:.2%} target")

    data = load_data(args.output / "train.npz")
    validation = load_data(args.output / "validation.npz")
    validation_order = batches(validation, args.batch_size)
    data_pass, epoch, offset, seen, best = 0, 0, 0, 0, None
    passes_per_epoch = None if args.target_epoch_minutes else 1
    epoch_times, active_seconds = [], 0.0
    if state is not None:
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        data_pass, epoch, offset, seen, best, passes_per_epoch, epoch_times, active_seconds = state["progress"]
        del state
    print(f"MS-GPT | {num_parameters(student):,}/{num_parameters(teacher):,} parameters "
          f"({reduction:.2%} smaller) | rank {rank} | {len(data['length']):,} molecules per epoch", flush=True)
    teacher_validation = validate(teacher, teacher, validation, validation_order, device, amp_dtype)
    print(f"Teacher validation {teacher_validation}", flush=True)
    if not epoch and not offset:
        print(f"Initial student validation {validate(student, teacher, validation, validation_order, device, amp_dtype)}",
              flush=True)

    epoch_clock = monotonic()

    def save_resume():
        atomic_save({"settings": settings, "model": student.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(),
                     "progress": (data_pass, epoch, offset, seen, best, passes_per_epoch, epoch_times,
                                  active_seconds + monotonic() - epoch_clock)}, resume)

    next_log = monotonic()
    next_save = next_log + 420
    while epoch < args.epochs:
        order = batches(data, args.batch_size, data_pass)
        calibration_batches = min(192, len(order))
        while offset < len(order):
            indices = order[offset]
            optimizer.zero_grad(set_to_none=True)
            loss, hidden = batch_loss(student, teacher, batch_tensors(data, indices, device), device,
                                      distill=True, amp_dtype=amp_dtype)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(factors + other, 1.0, error_if_nonfinite=not fp16)
            updates = data_pass * len(order) + offset
            warmup = min(1.0, (updates + 15) / 250)
            plan = args.epochs * (passes_per_epoch or 1) * len(order)
            decay = 0.25 + 0.75 * (1 + math.cos(math.pi * updates / plan)) / 2
            for group, rate in zip(optimizer.param_groups, (8e-5, 1e-5), strict=True):
                group["lr"] = rate * warmup * decay
            scaler.step(optimizer)
            scaler.update()
            offset += 1
            seen += len(indices)
            if passes_per_epoch is None and offset >= calibration_batches:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = active_seconds + monotonic() - epoch_clock
                estimated_minutes = elapsed * len(order) / (60 * offset)
                passes_per_epoch = max(1, round(args.target_epoch_minutes / estimated_minutes))
                print(f"Epoch calibration | {estimated_minutes:.1f} min per full data pass | "
                      f"{passes_per_epoch} full passes per epoch | "
                      f"{estimated_minutes * passes_per_epoch:.1f} min projected per epoch", flush=True)
            now = monotonic()
            if now >= next_log:
                print(f"Training | epoch {epoch + 1} | data pass {data_pass + 1} | "
                      f"batch {offset:,}/{len(order):,} | molecules {seen:,} | "
                      f"loss {loss.detach().item():.5f} | hidden {hidden.item():.5f}", flush=True)
                next_log = now + 60
            if now >= next_save and offset < len(order):
                save_resume()
                next_save = monotonic() + 420

        data_pass += 1
        offset = 0
        if data_pass % passes_per_epoch:
            save_resume()
            continue
        epoch += 1
        epoch_times.append(active_seconds + monotonic() - epoch_clock)
        metrics = validate(student, teacher, validation, validation_order, device, amp_dtype)
        current = {"epoch": epoch, **metrics}
        print(f"Validation {current}", flush=True)
        if best is None or metrics["token_nll"] < best["token_nll"]:
            best = current
            atomic_save({"architecture": "ms_gpt_factorized", "model_config": config, "ffn_rank": rank,
                         "model": student.state_dict(), "selection": best}, checkpoint)
        active_seconds, epoch_clock = 0.0, monotonic()
        save_resume()

    report = {"settings": settings, "teacher_parameters": num_parameters(teacher),
              "student_parameters": num_parameters(student), "parameter_reduction": reduction,
              "teacher_checkpoint_bytes": args.teacher.stat().st_size, "student_checkpoint_bytes": checkpoint.stat().st_size,
              "unique_training_molecules": len(data["length"]), "molecule_exposures": seen,
              "completed_epochs": epoch, "completed_data_passes": data_pass, "passes_per_epoch": passes_per_epoch,
              "training_seconds_by_epoch": epoch_times, "teacher_validation": teacher_validation, "selected": best,
              "checkpoint": str(checkpoint.resolve())}
    write_json(result, report)
    print(f"Training complete | {checkpoint} | epoch {best['epoch']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=MODEL_DIR / "ms_gpt_mlm.pt")
    parser.add_argument("--reduction", type=float, default=0.33)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--target-epoch-minutes", type=float,
                        help="Choose a whole number of full data passes near this duration")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if (not 0 < args.reduction < 1 or min(args.epochs, args.batch_size) < 1
            or (args.target_epoch_minutes is not None and args.target_epoch_minutes <= 0)):
        parser.error("Use a reduction between zero and one and positive batch and epoch counts.")
    train(args)

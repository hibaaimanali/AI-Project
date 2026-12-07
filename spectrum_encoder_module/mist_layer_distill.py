"""Train smaller MIST encoders with masked transformer activation supervision."""

import argparse
from contextlib import contextmanager
from itertools import combinations
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mist.metrics import cosine_distance, fingerprint_loss
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .distill_expand import mist_adducts
from .encoder_training import _identity, _parameters, _validation
from .expanded_encoder import prune_teacher
from .finetune_data import SEED, init_worker, prepare_cache, write_json
from .finetune_mist import atomic_save, tensor_batch
from .mist_encoder import MistEncoder
from .mist_pilot import CLIP_NORM, LOSS_WEIGHTS, WEIGHT_DECAY


REDUCTIONS = (0.40, 0.33, 0.25, 0.15)
EMA_DECAY = 0.998


def validate(model, records, batch_size, device, threshold=None):
    result = _validation(model, records, mist_adducts(records), batch_size, device,
                         tensor_batch, threshold=threshold)
    result.pop("threshold_sweep", None)
    return result


@torch.no_grad()
def calibrate_feedforward(teacher, student, kept, train, batch_size, device):
    """Fit the remaining FFN neurons to each teacher block's FFN output."""
    teacher_blocks = teacher.encoder.peak_attn_layers
    student_blocks = student.encoder.peak_attn_layers
    width = student_blocks[0].linear1.out_features
    hidden_size = student_blocks[0].linear2.out_features
    gram = torch.zeros((len(kept), width + 1, width + 1), device=device)
    cross = torch.zeros((len(kept), width + 1, hidden_size), device=device)
    observed = [None] * len(kept)
    valid = None

    def accumulate(slot):
        def hook(_module, _inputs, target):
            features = student_blocks[slot].activation(student_blocks[slot].linear1(observed[slot][valid]))
            design = torch.nn.functional.pad(features.float(), (0, 1), value=1)
            gram[slot].addmm_(design.T, design)
            cross[slot].addmm_(design.T, target[valid].float())
        return hook

    def capture(slot):
        def hook(_module, inputs):
            observed[slot] = inputs[0]
        return hook

    handles = []
    for slot, index in enumerate(kept):
        handles.append(teacher_blocks[index].linear1.register_forward_pre_hook(capture(slot)))
        handles.append(teacher_blocks[index].linear2.register_forward_hook(accumulate(slot)))
    try:
        indices = np.random.default_rng(SEED).choice(len(train), min(2048, len(train)), replace=False)
        for offset in range(0, len(indices), batch_size):
            batch, _ = tensor_batch(train, indices[offset:offset + batch_size], device)
            valid = torch.arange(batch["types"].shape[1], device=device)[:, None] < batch["num_peaks"]
            teacher(batch)
    finally:
        for handle in handles:
            handle.remove()

    for block, xtx, xty in zip(student_blocks, gram, cross, strict=True):
        diag = xtx.diagonal()[:-1]
        diag.add_(0.001 * diag.mean().clamp_min(1.0))
        fit = torch.linalg.solve(xtx, xty)
        block.linear2.weight.copy_(fit[:-1].T)
        block.linear2.bias.copy_(fit[-1])


def initialize_student(teacher, config, reduction, train, validation, args, device):
    layers = teacher.encoder.peak_attn_layers
    width = layers[0].linear1.in_features
    inner = layers[0].linear1.out_features
    teacher_count = _parameters(teacher)
    max_count = math.floor(teacher_count * (1 - reduction))
    layer_count = len(layers)
    dims_per_neuron = 2 * width + 1
    best_score = -math.inf
    for depth in (layer_count, layer_count - 1):
        count_without_dropped_layers = teacher_count - (layer_count - depth) * _parameters(layers[0])
        removed = max(0, math.ceil((count_without_dropped_layers - max_count) / (depth * dims_per_neuron)))
        inner_width = (inner - removed) // 32 * 32
        if inner_width < 32:
            continue
        for prefix in combinations(range(layer_count - 1), depth - 1):
            kept = (*prefix, layer_count - 1)
            candidate, candidate_config = prune_teacher(teacher, config, kept, inner_width)
            original_score = validate(candidate, validation, args.batch_size, device)["tanimoto"]
            calibrate_feedforward(teacher, candidate, kept, train, args.batch_size, device)
            calibrated_score = validate(candidate, validation, args.batch_size, device)["tanimoto"]
            if original_score > calibrated_score:
                candidate, _ = prune_teacher(teacher, config, kept, inner_width)
            score = max(original_score, calibrated_score)
            print(f"Initialization {reduction:.0%} | layers {kept} | FFN {inner_width} | "
                  f"Tanimoto {original_score:.5f} pruned, {calibrated_score:.5f} calibrated",
                  flush=True)
            if score > best_score:
                best_model, best_config, best_kept, best_score = candidate, candidate_config, kept, score
    if best_score == -math.inf:
        raise RuntimeError(f"No MIST architecture fits the {reduction:.0%} reduction")
    return best_model, best_config, best_kept


@contextmanager
def activations(model, layer_ids, captured):
    def capture(index):
        def hook(_module, _inputs, output):
            captured[index] = output[0]
        return hook

    layers = model.encoder.peak_attn_layers
    handles = [layers[index].register_forward_hook(capture(slot)) for slot, index in enumerate(layer_ids)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def step(student, teacher, student_hidden, teacher_hidden, optimizer, batch, target, device):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        with torch.no_grad():
            teacher_probability, _ = teacher(batch)
        probability, auxiliary = student(batch)

    labeled, _ = fingerprint_loss(probability.float(), target,
                                  [value.float() for value in auxiliary["intermediate_predictions"]],
                                  **LOSS_WEIGHTS)
    soft = cosine_distance(probability.float(), teacher_probability.float()).mean()
    valid = torch.arange(batch["types"].shape[1], device=device)[:, None] < batch["num_peaks"]
    mask = valid.unsqueeze(-1)
    hidden_loss = []
    for actual, expected in zip(student_hidden, teacher_hidden, strict=True):
        expected = expected.float()
        error = ((actual.float() - expected).square() * mask).sum()
        energy = (expected.square() * mask).sum().clamp_min(1.0)
        hidden_loss.append(error / energy)
    hidden = torch.stack(hidden_loss).mean()
    loss = 0.4 * labeled + 0.6 * soft + 0.2 * hidden
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), CLIP_NORM, error_if_nonfinite=True)
    optimizer.step()
    return torch.stack((loss.detach(), hidden.detach(), soft.detach()))


def epoch_order(lengths, epoch, batch_size):
    # Group similar peak counts while shuffling batches and visiting every row once.
    rng = np.random.default_rng(SEED + epoch)
    order = rng.permutation(len(lengths))
    block_size = 64 * batch_size
    for start in range(0, len(order), block_size):
        block = order[start:start + block_size]
        block[:] = block[np.argsort(lengths[block], kind="stable")]
    full = len(order) // batch_size * batch_size
    batches = rng.permutation(order[:full].reshape(-1, batch_size), axis=0)
    return np.concatenate((batches.reshape(-1), order[full:]))


def train_candidate(args, device, teacher, config, teacher_validation, teacher_test, records, reduction):
    train, validation, test = records
    out = args.output / f"reduce_{round(100 * reduction)}"
    out.mkdir(exist_ok=True)
    report_path = out / "report.json"
    checkpoint = out / "student.ckpt"
    resume = out / "resume.pt"
    settings = {
        "teacher": _identity(args.teacher),
        "caches": [_identity(args.output / f"{name}.bin") for name in ("train", "validation", "test")],
        "batch_size": args.batch_size, "max_epochs": args.epochs, "seed": SEED,
        "retention": args.retention, "target_reduction": reduction, "device": str(device),
    }

    def same_training(original):
        return all(original[key] == value for key, value in settings.items() if key != "retention")

    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not same_training(report["settings"]) or not checkpoint.is_file():
            raise RuntimeError(f"Existing report or checkpoint is incompatible with {out}")
        return {**report, "met_retention": report["test_retention"] >= args.retention}

    state = None
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if not same_training(state["settings"]):
            raise RuntimeError(f"Resume settings differ in {out}")
        student_config, kept = state["config"], state["kept"]
        student, _ = prune_teacher(teacher, config, kept, student_config["feedforward_size"])
        student.load_state_dict(state["model"])
    else:
        student, student_config, kept = initialize_student(teacher, config, reduction, train, validation, args, device)

    teacher_count, student_count = _parameters(teacher), _parameters(student)
    parameter_reduction = 1 - student_count / teacher_count
    if parameter_reduction < reduction:
        raise RuntimeError(f"Parameter reduction {parameter_reduction:.2%} misses {reduction:.2%}")
    student.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=8e-5, weight_decay=WEIGHT_DECAY,
                                  fused=device.type == "cuda")
    ema = AveragedModel(student, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY)).eval()
    epoch, offset, steps, best, stale = 0, 0, 0, None, 0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        epoch, offset, steps, best, stale = state["progress"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state

    print(f"Training {reduction:.0%} | {student_count:,}/{teacher_count:,} parameters "
          f"({parameter_reduction:.2%} smaller) | {len(train):,} usable training spectra per epoch | "
          f"resume epoch {epoch + 1} offset {offset:,}", flush=True)
    student_hidden, teacher_hidden = [None] * len(kept), [None] * len(kept)
    best_gate = teacher_validation["tanimoto"] * args.retention
    lengths = train["length"].copy()
    next_log, next_save = monotonic(), monotonic() + 420
    max_steps = args.epochs * math.ceil(len(train) / args.batch_size)

    def save_resume():
        atomic_save({"settings": settings, "config": student_config, "kept": kept,
                     "model": student.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                     "progress": (epoch, offset, steps, best, stale), "cpu_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, resume)

    def report_progress(current):
        nonlocal best, stale
        score = current["tanimoto"]
        old_score = best["validation"]["tanimoto"] if best else -math.inf
        stale = stale + 1 if score < old_score + 0.0005 else 0
        if score > old_score:
            best = {"validation": current, "epoch": epoch, "optimizer_step": steps}
            atomic_save({"architecture": "mist_student", "config": {"model": student_config},
                         "ema_model": ema.module.state_dict(), "settings": settings,
                         "selection": best, "teacher_parameters": teacher_count,
                         "parameter_reduction": parameter_reduction, "retained_teacher_layers": kept}, checkpoint)
        print(f"Validation {reduction:.0%} | epoch {epoch} | Tanimoto {score:.5f} | "
              f"{score / teacher_validation['tanimoto']:.2%} teacher retention", flush=True)

    with activations(teacher, kept, teacher_hidden), activations(student, range(len(kept)), student_hidden):
        while epoch < args.epochs and stale < 2 and (best is None or best["validation"]["tanimoto"] < best_gate):
            order = epoch_order(lengths, epoch, args.batch_size)
            while offset < len(order):
                indices = order[offset:offset + args.batch_size]
                batch, target = tensor_batch(train, indices, device)
                warmup = min(1, (steps + 25) / 400)
                decay = 0.2 + 0.8 * (1 + math.cos(math.pi * steps / max_steps)) / 2
                optimizer.param_groups[0]["lr"] = 8e-5 * warmup * decay
                losses = step(student, teacher, student_hidden, teacher_hidden, optimizer, batch, target, device)
                ema.update_parameters(student)
                steps += 1
                offset += len(indices)
                now = monotonic()
                if now >= next_log:
                    total_loss, hidden_loss, soft_loss = losses.tolist()
                    print(f"Training {reduction:.0%} | epoch {epoch + 1} | {offset:,}/{len(train):,} | "
                          f"step {steps:,} | loss {total_loss:.5f} | hidden {hidden_loss:.5f} | soft {soft_loss:.5f}",
                          flush=True)
                    next_log = now + 60
                if now >= next_save and offset < len(order):
                    save_resume()
                    next_save = monotonic() + 420
            epoch += 1
            offset = 0
            report_progress(validate(ema.module, validation, args.batch_size, device))
            save_resume()

    frozen = MistEncoder(checkpoint, device)
    if frozen.parameter_count != student_count:
        raise RuntimeError("Reloaded student parameter count differs from the trained model")
    student_test = validate(frozen.model, test, args.batch_size, device, threshold=best["validation"]["threshold"])
    retention = student_test["tanimoto"] / teacher_test["tanimoto"]
    report = {
        "settings": settings, "checkpoint": str(checkpoint.resolve()),
        "teacher_parameters": teacher_count, "student_parameters": student_count,
        "parameter_reduction": parameter_reduction,
        "teacher_checkpoint_bytes": args.teacher.stat().st_size, "student_checkpoint_bytes": checkpoint.stat().st_size,
        "retained_teacher_layers": kept, "feedforward_width": student_config["feedforward_size"],
        "usable_training_spectra": len(train), "completed_epochs": epoch, "spectrum_exposures": len(train) * epoch,
        "selected_epoch": best["epoch"], "student_validation": best["validation"],
        "validation_retention": best["validation"]["tanimoto"] / teacher_validation["tanimoto"],
        "student_test": student_test, "test_retention": retention, "met_retention": retention >= args.retention,
    }
    write_json(report_path, report)
    print(f"Holdout {reduction:.0%} | teacher {teacher_test['tanimoto']:.5f} | "
          f"student {student_test['tanimoto']:.5f} | retention {retention:.2%}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Labeled source parquet")
    parser.add_argument("--prior", type=Path, required=True, help="Directory with the existing molecule-disjoint split")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4, help="Maximum full passes for each candidate")
    parser.add_argument("--retention", type=float, default=0.95, help="Fraction of the teacher score to retain")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.workers) < 1:
        parser.error("Epoch count, batch size and worker count must be positive")
    if not 0 < args.retention <= 1:
        parser.error("Retention must be in (0, 1]")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    init_worker()
    train, _ = prepare_cache(args.data, args.output, "train", args.workers,
                             np.load(args.prior / "train_rows.npy", allow_pickle=False))
    validation, _ = prepare_cache(args.prior / "validation.parquet", args.output, "validation", args.workers)
    test, _ = prepare_cache(args.prior / "test.parquet", args.output, "test", args.workers)
    payload = torch.load(args.teacher, map_location="cpu", weights_only=True, mmap=True)
    teacher = MistEncoder(args.teacher, device, payload=payload).model.requires_grad_(False)
    config = payload["config"]["model"]
    del payload
    records = train, validation, test
    teacher_validation = validate(teacher, validation, args.batch_size, device)
    teacher_test = validate(teacher, test, args.batch_size, device, threshold=teacher_validation["threshold"])
    print(f"Teacher | validation {teacher_validation['tanimoto']:.5f} | holdout {teacher_test['tanimoto']:.5f} "
          f"({len(test):,} usable spectra) | target {args.retention * teacher_test['tanimoto']:.5f}", flush=True)
    attempts = []
    for reduction in REDUCTIONS:
        torch.manual_seed(SEED)
        attempt = train_candidate(args, device, teacher, config, teacher_validation, teacher_test, records, reduction)
        attempts.append(attempt)
        if attempt["met_retention"]:
            break
    selected = next((report for report in attempts if report["met_retention"]),
                    max(attempts, key=lambda report: report["validation_retention"]))
    write_json(args.output / "summary.json", {"teacher_validation": teacher_validation, "teacher_test": teacher_test,
                                              "target_retention": args.retention, "selected": selected,
                                              "attempts": attempts})
    print(f"Distillation complete | {selected['parameter_reduction']:.2%} smaller | "
          f"{selected['test_retention']:.2%} holdout retention | {selected['checkpoint']}", flush=True)


if __name__ == "__main__":
    main()

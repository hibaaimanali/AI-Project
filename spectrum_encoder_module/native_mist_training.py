"""Benchmark and train matched native MIST spectral arms on one GPU."""

import argparse
from collections import deque
from datetime import datetime
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mist.metrics import cosine_distance, fingerprint_loss
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import SEED, write_json
from .finetune_mist import atomic_save
from .mist_encoder import MistEncoder
from .mist_pilot import LOSS_WEIGHTS
from .native_mist import EXPLICIT_PEAKS, MAX_PEAKS, NATIVE_ARCHITECTURE, RESIDUAL_WIDTH, NativeSpectrumMist, native_batch
from .native_mist_data import identity
from .native_mist_eligibility import epoch_requirement
from .raw_spectra import open_cache, raw_adducts


ARMS = {"control": 0, "residual": RESIDUAL_WIDTH}
EMA_DECAY = 0.999
VALIDATE_INTERVAL = 900
LEARNING_RATE = 8e-5
FINGERPRINT_KD = 0.25
SUMMARY_KD = 0.10


class PairedTrainingData:
    def __init__(self, raw_cache, output, warm):
        training, self.training_report = open_cache(raw_cache, "train")
        self.training = np.array(training, copy=True) if warm else training
        self.validation, _ = open_cache(raw_cache, "validation")
        self.adducts = raw_adducts(self.validation)
        self.mist_rejected = np.ones(len(self.validation), dtype=bool)
        with np.load(raw_cache / "fallback_codebook" / "blend_student_validation.npz", allow_pickle=False) as support:
            self.mist_rejected[support["positions"]] = False
        self.paired_rows = np.load(output / "paired_raw_indices.npy", allow_pickle=False)
        self.probabilities = np.load(output / "paired_probabilities.npy", allow_pickle=False,
                                     mmap_mode=None if warm else "r")
        self.summaries = np.load(output / "paired_summaries.npy", allow_pickle=False, mmap_mode=None if warm else "r")
        if len(self.probabilities) != len(self.paired_rows) or len(self.summaries) != len(self.paired_rows):
            raise RuntimeError("Paired teaching targets and raw indices differ in length")

    def batch(self, indices, paired, device):
        rows = np.concatenate((indices, self.paired_rows[paired]))
        inputs, fingerprints = native_batch(self.training, rows, device)
        soft = torch.as_tensor(self.probabilities[paired], dtype=torch.float32, device=device)
        summaries = torch.as_tensor(self.summaries[paired], dtype=torch.float32, device=device)
        return inputs, fingerprints, soft, summaries


def _models(checkpoint, device):
    torch.manual_seed(SEED)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = payload["config"]["model"]
    backbone = MistEncoder(checkpoint, "cpu", payload=payload).model
    control = NativeSpectrumMist(config, backbone=backbone)
    residual = NativeSpectrumMist(config, RESIDUAL_WIDTH)
    read = residual.load_state_dict(control.state_dict(), strict=False)
    if read.unexpected_keys or not all(name.startswith(("attention_residuals.", "unfolding_residuals.")) for name in read.missing_keys):
        raise RuntimeError("The two native arm initializations differ outside new residuals")
    models = {"control": control.to(device), "residual": residual.to(device)}
    if any(not parameter.requires_grad for model in models.values() for parameter in model.parameters()):
        raise RuntimeError("A retained learned parameter is frozen")
    return models, config


def _optimizer(model):
    inherited, adapters = [], []
    for name, parameter in model.named_parameters():
        (inherited if name.startswith(("blocks.", "pairwise_featurizer.", "decoder.")) else adapters).append(parameter)
    return torch.optim.AdamW([{"params": inherited, "lr": LEARNING_RATE, "scale": 1.0},
                              {"params": adapters, "lr": 3 * LEARNING_RATE, "scale": 3.0}],
                             weight_decay=1e-5, fused=True)


def _train_step(model, optimizer, batch):
    inputs, target, soft, summaries = batch
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        probability, outputs = model(inputs)
    prediction = probability.float()
    loss, _ = fingerprint_loss(prediction, target, [value.float() for value in outputs["intermediate_predictions"]],
                               **LOSS_WEIGHTS)
    loss = loss + FINGERPRINT_KD * cosine_distance(prediction[-len(soft):], soft).mean()
    loss = loss + SUMMARY_KD * cosine_distance(outputs["summary"][-len(soft):].float(), summaries).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


@torch.inference_mode()
def _check_initialization(models, example):
    predictions = [model.eval()(example)[0] for model in models.values()]
    error = float((predictions[0] - predictions[1]).abs().max())
    if error > 1e-6:
        raise RuntimeError(f"Zero-output residual arm starts with different predictions: {error}")
    for model in models.values():
        model.train()
    return error


def benchmark(args, device):
    data = PairedTrainingData(args.raw_cache, args.output, warm=False)
    rng = np.random.default_rng(SEED)
    results = []
    for batch_size in (args.batch_size, 32, 24):
        try:
            models, _ = _models(args.output / "student.ckpt", device)
            optimizers = {name: _optimizer(model) for name, model in models.items()}
            ema = {name: AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY)) for name, model in models.items()}
            paired_count = max(2, batch_size // 8)
            indices = rng.choice(len(data.training), size=(24, batch_size - paired_count), replace=False)
            paired = rng.choice(len(data.paired_rows), size=(24, paired_count), replace=False)
            sample = data.batch(indices[0], paired[0], device)
            initial = _check_initialization(models, tuple(value[:2] for value in sample[0]))
            durations = {name: 0.0 for name in models}
            torch.cuda.reset_peak_memory_stats(device)
            elapsed = monotonic()
            for step in range(len(indices)):
                batch = data.batch(indices[step], paired[step], device)
                for name, model in models.items():
                    started = monotonic()
                    loss = _train_step(model, optimizers[name], batch)
                    ema[name].update_parameters(model)
                    torch.cuda.synchronize(device)
                    if step >= 4:
                        durations[name] += monotonic() - started
            seconds = monotonic() - elapsed
            result = {"batch_size": batch_size, "paired_per_batch": paired_count, "timed_steps_per_arm": 20,
                      "seconds": seconds, "native_spectrum_spectra_per_second":
                      {name: batch_size * 20 / duration for name, duration in durations.items()},
                      "paired_batch_counterfactual_spectra_per_second": batch_size * 20 / sum(durations.values()),
                      "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                      "initial_max_absolute_probability_error": initial,
                      "capacity": {name: model.parameter_breakdown() for name, model in models.items()},
                      "final_batch_loss": float(loss), "attempts": results}
            write_json(args.output / "native_benchmark.json", result)
            print(f"Benchmark batch {batch_size} | {result['native_spectrum_spectra_per_second']} | "
                  f"peak CUDA {result['peak_gpu_gib']:.2f} GiB | parity {initial:g}", flush=True)
            return result
        except torch.cuda.OutOfMemoryError as error:
            results.append({"batch_size": batch_size, "out_of_memory": str(error)})
            for variables in ("ema", "optimizers", "models"):
                if variables in locals():
                    locals()[variables].clear()
            torch.cuda.empty_cache()
    raise RuntimeError("Native pairwise comparison exceeds GPU memory with a batch of 24")


def validation(model, data, size, device):
    probability, target = collect_predictions(model, data.validation, size, device, native_batch)
    result = fingerprint_report(probability, target, data.adducts)
    rejected = data.mist_rejected
    result["mist_rejected"] = fingerprint_report(probability[rejected], target[rejected], data.adducts[rejected],
                                                 threshold=result["threshold"])
    result["mist_supported"] = fingerprint_report(probability[~rejected], target[~rejected], data.adducts[~rejected],
                                                  threshold=result["threshold"])
    return result


def train(args, device):
    cutoff = datetime.fromisoformat(args.deadline)
    if cutoff.tzinfo is None:
        raise ValueError("The GPU training deadline must include a UTC offset")
    marks = json.loads((args.output / "native_benchmark.json").read_text(encoding="utf-8"))
    batch_size = marks["batch_size"]
    paired_count = marks["paired_per_batch"]
    supervised_count = batch_size - paired_count
    data = PairedTrainingData(args.raw_cache, args.output, warm=True)
    minimum = epoch_requirement(len(data.training), supervised_count)
    minimum_step = minimum["first_eligible_update_per_arm"]
    models, config = _models(args.output / "student.ckpt", device)
    optimizers = {name: _optimizer(model) for name, model in models.items()}
    ema = {name: AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY)) for name, model in models.items()}
    settings = {"deadline": args.deadline, "batch_size": batch_size, "paired_per_batch": paired_count, "seed": SEED,
                "paired_training_data": identity(args.output / "paired_targets.json"),
                "raw_training_data": identity(args.raw_cache / "raw_train.bin"),
                "student": identity(args.output / "student.ckpt"), "shared_weights_trainable": True}
    resume = args.output / "native_resume.pt"
    previous = args.output / "native_resume_previous.pt"
    status_path = args.output / "native_training_status.json"
    report_path = args.output / "native_training_report.json"
    steps = 0
    elapsed = 0.0
    best = None
    qualified = None
    shared_best = args.output / "native_best_pair.pt"
    qualified_path = args.output / "native_qualified_pair.pt"
    if qualified_path.exists():
        qualified = torch.load(qualified_path, map_location="cpu", weights_only=True, mmap=True)["selection"]
    if shared_best.exists():
        with torch.serialization.safe_globals([]):
            selected = torch.load(shared_best, map_location="cpu", weights_only=True, mmap=True)
        best = selected["selection"]
        del selected
    for path in (resume, previous):
        if not path.exists():
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except (OSError, RuntimeError, EOFError) as error:
            print(f"Cannot read {path.name}: {error}", flush=True)
            continue
        if state["settings"] != settings:
            raise RuntimeError("Matched training resume settings differ")
        steps, elapsed = state["steps"], state["training_seconds"]
        for name in models:
            models[name].load_state_dict(state["model"][name], strict=True)
            optimizers[name].load_state_dict(state["optimizer"][name])
            ema[name].load_state_dict(state["ema"][name], strict=True)
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"], device)
        del state
        print(f"Resumed both native arms at step {steps:,}", flush=True)
        break
    began = monotonic()
    remaining = (cutoff - datetime.now(cutoff.tzinfo)).total_seconds()
    deadline = began + max(0, remaining)
    initial_steps = steps
    batch_order = None
    current_epoch = -1
    pair_epochs = -1
    teacher_order = None
    losses = {name: deque(maxlen=128) for name in models}
    eval_batch_size = min(batch_size, 64)

    def selections():
        nonlocal best, qualified
        metrics = {name: validation(tracker.module, data, eval_batch_size, device) for name, tracker in ema.items()}
        combined = sum(result["tanimoto"] for result in metrics.values()) / len(metrics)
        current = {"step": steps, "spectra_per_arm": batch_size * steps, "arm_validation": metrics,
                   "mean_arm_validation_tanimoto": combined}
        if best is None or combined > best["mean_arm_validation_tanimoto"]:
            best = current
            atomic_save({"configuration": config, "selection": best,
                         "states": {name: tracker.module.state_dict() for name, tracker in ema.items()}}, shared_best)
        if steps >= minimum_step and (qualified is None or combined > qualified["mean_arm_validation_tanimoto"]):
            qualified = current
            atomic_save({"configuration": config, "selection": qualified, "epoch_requirement": minimum,
                         "states": {name: tracker.module.state_dict() for name, tracker in ema.items()}}, qualified_path)
        with (args.output / "native_validation.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(current) + "\n")
        print(f"Native validation | step {steps:,} each | control {metrics['control']['tanimoto']:.5f} | "
              f"residual {metrics['residual']['tanimoto']:.5f} | shared-step average {combined:.5f}", flush=True)
        return current

    def save():
        atomic_save({"settings": settings, "steps": steps, "training_seconds": elapsed + monotonic() - began,
                     "model": {name: model.state_dict() for name, model in models.items()},
                     "optimizer": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                     "ema": {name: tracker.state_dict() for name, tracker in ema.items()},
                     "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state(device)}, resume, backup=previous)

    def status(stage):
        now = monotonic()
        result = {"stage": stage, "settings": settings, "training_seconds": elapsed + now - began,
                  "optimizer_steps_per_arm": steps, "spectrum_exposures_per_arm": steps * batch_size,
                  "primary_exposures_per_arm": steps * supervised_count, "paired_exposures_per_arm": steps * paired_count,
                  "primary_passes_per_arm": steps * supervised_count / len(data.training),
                  "primary_completed_epochs": steps * supervised_count // len(data.training), "epoch_requirement": minimum,
                  "spectra_per_second_per_arm": (steps - initial_steps) * batch_size / max(1, now - began),
                  "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                  "seconds_remaining": max(0, deadline - now), "best": best,
                  "capacities": {name: model.parameter_breakdown() for name, model in models.items()},
                  "loss": {name: float(torch.stack(tuple(values)).mean()) for name, values in losses.items() if values}}
        write_json(status_path, result)
        return result

    for model in models.values():
        model.train()
    next_log, next_save = monotonic(), monotonic() + VALIDATE_INTERVAL
    if best is None:
        selections()
    while monotonic() < deadline:
        epoch, offset = divmod(steps * supervised_count, len(data.training))
        if epoch != current_epoch:
            batch_order = np.random.default_rng(SEED + epoch).permutation(len(data.training))
            current_epoch = epoch
        primary = batch_order[offset:offset + supervised_count]
        if len(primary) < supervised_count:
            following = np.random.default_rng(SEED + epoch + 1).permutation(len(data.training))
            primary = np.concatenate((primary, following[:supervised_count - len(primary)]))
        teacher_epoch, teacher_offset = divmod(steps * paired_count, len(data.paired_rows))
        if teacher_epoch != pair_epochs:
            teacher_order = np.random.default_rng(SEED + 137 + teacher_epoch).permutation(len(data.paired_rows))
            pair_epochs = teacher_epoch
        paired = teacher_order[teacher_offset:teacher_offset + paired_count]
        if len(paired) < paired_count:
            following = np.random.default_rng(SEED + 138 + teacher_epoch).permutation(len(data.paired_rows))
            paired = np.concatenate((paired, following[:paired_count - len(paired)]))
        batch = data.batch(primary, paired, device)
        progress = min(1, (elapsed + monotonic() - began) / max(1, elapsed + remaining))
        rate = LEARNING_RATE * min(1, (steps + 100) / 800) * (0.2 + 0.4 * (1 + math.cos(math.pi * progress)))
        for name, model in models.items():
            optimizer = optimizers[name]
            for group in optimizer.param_groups:
                group["lr"] = rate * group["scale"]
            losses[name].append(_train_step(model, optimizer, batch))
            ema[name].update_parameters(model)
        steps += 1
        now = monotonic()
        if now >= next_log:
            current = status("training")
            print(f"Native training | {steps:,} updates each | {steps * batch_size:,} exposures each | "
                  f"{current['spectra_per_second_per_arm']:.1f} spectra/s/arm | "
                  f"{current['seconds_remaining'] / 3600:.2f} h remaining", flush=True)
            next_log = now + 60
        if now >= next_save:
            selections()
            save()
            next_save = monotonic() + VALIDATE_INTERVAL
    if not steps:
        raise RuntimeError("No matched updates fit before the training deadline")
    endpoint = selections()
    save()
    if steps < minimum_step or qualified is None:
        status("minimum_epochs_unmet")
        raise RuntimeError(f"The deadline allowed {steps:,} paired updates; three full primary epochs need {minimum_step:,}")
    stored = torch.load(qualified_path, map_location="cpu", weights_only=True, mmap=True)
    for name, width in ARMS.items():
        selected = {"step": qualified["step"], "validation": qualified["arm_validation"][name], "epoch_requirement": minimum}
        atomic_save({"architecture": NATIVE_ARCHITECTURE, "backbone_config": config, "residual_width": width,
                     "model": stored["states"][name], "selection": selected}, args.output / f"{name}.ckpt")
    result = {**status("complete"), "selected": qualified, "endpoint": endpoint, "explicit_peak_tokens": EXPLICIT_PEAKS,
              "measured_peaks_in_summary": MAX_PEAKS, "fingerprint_distillation_weight": FINGERPRINT_KD,
              "summary_distillation_weight": SUMMARY_KD, "total_train_readings": len(data.training),
              "stop_reason": "training_deadline", "common_selection_rule": "mean all-reading validation Tanimoto of the two arms"}
    write_json(report_path, result)
    write_json(status_path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("benchmark", "train"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-cache", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--deadline")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    (benchmark if args.phase == "benchmark" else train)(args, device)


if __name__ == "__main__":
    main()

"""Continue the selected Recursive MIST checkpoint on a local device."""

import argparse
from copy import deepcopy
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mist.metrics import soft_tanimoto_distance
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .encoder_validation import CALIBRATION_THRESHOLDS, collect_predictions
from .finetune_data import write_json
from .finetune_mist import atomic_save
from .metrics import fingerprint_metrics
from .native_mist import MAX_PEAKS, NATIVE_ARCHITECTURE, NativeSpectrumMist, native_batch
from .native_mist_data import identity
from .wide_native_lock import run_lock
from .wide_native_model import optimizer_for
from .wide_native_resume import VerifiedResume
from .wide_native_train import BatchStream


CACHE_DTYPE = np.dtype([("mz", np.float32, MAX_PEAKS), ("intensity", np.float16, MAX_PEAKS),
                        ("length", np.uint8), ("target", np.uint8, 512)])


def validate(model, holdout, device, batch_size):
    probabilities, targets = collect_predictions(model, holdout, batch_size, device, native_batch)
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Nonfinite fingerprint probabilities in validation")
    metrics = ({"threshold": threshold, **fingerprint_metrics(probabilities >= threshold, targets)}
               for threshold in CALIBRATION_THRESHOLDS)
    return {**max(metrics, key=lambda result: result["tanimoto"]), "spectra": len(holdout)}


def train_update(model, optimizer, records, indices, microbatch, device):
    optimizer.zero_grad(set_to_none=True)
    pieces = len(indices) // microbatch
    total = torch.zeros((), device=device)
    for part in np.split(indices, pieces):
        inputs, target = native_batch(records, part, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            probability, _ = model(inputs)
        loss = soft_tanimoto_distance(probability.float(), target).mean() / pieces
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    loss_value, norm_value = float(total), float(norm)
    if not np.isfinite(loss_value) or norm_value > 128:
        raise RuntimeError(f"Unstable update: loss {loss_value}, gradient norm {norm_value}")
    optimizer.step()
    return loss_value


def train(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(825)
    budget = args.hours * 3600
    train_path, validation_path = (args.data / name for name in ("train.npy", "validation.npy"))
    training = np.load(train_path, mmap_mode="r", allow_pickle=False)
    holdout = np.load(validation_path, mmap_mode="r", allow_pickle=False)
    if (training.dtype, len(training), holdout.dtype, len(holdout)) != (CACHE_DTYPE, 2265688, CACHE_DTYPE, 8192):
        raise ValueError("The cache does not match the Recursive MIST train and validation splits")
    settings = {"checkpoint": identity(args.checkpoint), "training": identity(train_path),
                "validation": identity(validation_path), "hours": args.hours, "batch_size": args.batch_size,
                "microbatch": args.microbatch, "threads": args.threads, "device": device.type, "loss": "soft-tanimoto"}
    payload = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if payload["architecture"] != NATIVE_ARCHITECTURE:
        raise ValueError("Expected a Recursive MIST checkpoint")
    config, ranks = payload["backbone_config"], payload["residual_width"]
    model = NativeSpectrumMist(config, ranks)
    model.load_state_dict(payload["model"], strict=True)
    del payload
    model.to(device)
    optimizer = optimizer_for(model, device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    sampler = BatchStream(len(training), args.batch_size, seed=825)
    resume = VerifiedResume(args.output)
    saved, _ = resume.restore()
    if saved is None:
        steps, elapsed = 0, 0.0
        baseline = best = None
    else:
        execution_settings = {"device", "microbatch", "threads"}
        if ({k: v for k, v in saved["settings"].items() if k not in execution_settings}
                != {k: v for k, v in settings.items() if k not in execution_settings}):
            raise ValueError("Resume snapshot belongs to another training configuration")
        steps, elapsed = saved["steps"], saved["active_seconds"]
        model.load_state_dict(saved["model"])
        optimizer_state = deepcopy(saved["optimizer"])
        for group in optimizer_state["param_groups"]:
            group["fused"] = device.type == "cuda"
        optimizer.load_state_dict(optimizer_state)
        ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            if saved["gpu_rng"] is None:
                torch.cuda.manual_seed(825 + steps)
            else:
                torch.cuda.set_rng_state(saved["gpu_rng"], device)
        baseline, best = saved["baseline"], saved["best"]
        del saved, optimizer_state
    selected = args.output / "selected.ckpt"
    status = {"pid": os.getpid(), "settings": settings, "budget_seconds": budget}

    def log(stage, **values):
        record = {"stage": stage, "utc": datetime.now(timezone.utc).isoformat(), "updates": steps,
                  "spectra_seen": steps * args.batch_size, "active_seconds": elapsed, "best": best, **values}
        print(json.dumps(record), flush=True)
        write_json(args.output / "training_status.json", {**status, **record})

    def save_model(path, metrics):
        atomic_save({"architecture": NATIVE_ARCHITECTURE, "backbone_config": config, "residual_width": ranks,
                     "model": ema.module.state_dict(), "selection": {"validation": metrics}}, path)

    def save_progress():
        resume.save({"settings": settings, "steps": steps, "active_seconds": elapsed,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                     "schedule": {"budget_seconds": budget}, "sampler": sampler.cursor(steps),
                     "cpu_rng": torch.get_rng_state(),
                     "gpu_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                     "baseline": baseline, "best": best})

    if baseline is None:
        log("baseline_validation")
        baseline = best = validate(ema.module, holdout, device, args.microbatch)
        save_model(selected, best)
    log("training", baseline=baseline)
    model.train()
    session_start = steps
    next_save = elapsed + 900
    next_validation = elapsed + 3600
    while elapsed < budget:
        began = monotonic()
        factor = min(1.0, (steps + 10) / 100) * (1 - 0.75 * min(1.0, elapsed / budget))
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        loss_value = train_update(model, optimizer, training, sampler.indices(steps), args.microbatch, device)
        ema.update_parameters(model)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        steps += 1
        elapsed += monotonic() - began
        if steps <= session_start + 5 or steps % 20 == 0:
            log("training", loss=loss_value, spectra_per_second=steps * args.batch_size / elapsed)
        if elapsed >= next_validation or elapsed >= budget:
            log("validation")
            result = validate(ema.module, holdout, device, args.microbatch)
            if result["tanimoto"] > best["tanimoto"]:
                best = result
                save_model(selected, best)
            log("validation_done", validation=result)
            next_validation += 3600
            if elapsed >= budget:
                save_model(args.output / "continued.ckpt", result)
        if steps == session_start + 3 or elapsed >= next_save or elapsed >= budget:
            save_progress()
            next_save = elapsed + 900
            log("checkpoint_saved")
    log("complete", baseline=baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=14)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--microbatch", type=int, default=128)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.hours, args.batch_size, args.microbatch, args.threads) <= 0 or args.batch_size % args.microbatch:
        parser.error("provide a positive budget and a microbatch that divides the effective batch")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("the CUDA trainer requires a GPU with bfloat16 support")
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    with run_lock(args.output / "training.lock"):
        train(args)


if __name__ == "__main__":
    main()

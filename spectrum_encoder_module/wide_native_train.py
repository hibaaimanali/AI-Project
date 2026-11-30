"""Run widened spectrum-only MIST for a restartable active training budget."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .finetune_data import SEED, write_json
from .finetune_mist import atomic_save
from .native_mist import NATIVE_ARCHITECTURE
from .native_mist_data import identity
from .native_mist_eligibility import epoch_requirement
from .native_mist_training import EMA_DECAY, PairedTrainingData, validation
from .wide_native_benchmark import workspace_compile_environment
from .wide_native_lock import RunInUse, child_of, legacy_owner, run_lock
from .wide_native_model import (ADAPTER_LR, BACKBONE_LR, BCE_WEIGHT, FINGERPRINT_KD, POSITIVE_BCE, RANKS,
                                SUMMARY_KD, SUPERVISED, NonfiniteStep, choose_forward, optimizer_for, rank_ledger, widen)
from .wide_native_recovery import gradient_audit, safe_update
from .wide_native_resume import VerifiedResume


SAVE_SECONDS = 300
VALIDATE_SECONDS = 900
AUDIT_INTERVAL = 2048
SCHEDULE_VERSION = 1


class BatchStream:
    def __init__(self, size, count, seed):
        self.size = size
        self.count = count
        self.seed = seed
        self.epoch = -1
        self.order = None

    def cursor(self, steps):
        return list(divmod(steps * self.count, self.size))

    def indices(self, steps):
        epoch, offset = self.cursor(steps)
        if epoch != self.epoch:
            self.order = np.random.default_rng(self.seed + epoch).permutation(self.size)
            self.epoch = epoch
        items = self.order[offset:offset + self.count]
        if len(items) < self.count:
            upcoming = np.random.default_rng(self.seed + epoch + 1).permutation(self.size)
            items = np.concatenate((items, upcoming[:self.count - len(items)]))
        return items


def schedule(steps, active_seconds, budget_seconds, full_epochs):
    progress = min(1, active_seconds / budget_seconds)
    return {"version": SCHEDULE_VERSION, "learning_rate_multiplier": min(1, (steps + 200) / 1800) *
            (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2),
            "teacher_multiplier": max(0.25, 1 - full_epochs / 6), "budget_fraction": progress}


def train(args, device):
    output = args.output
    budget = args.hours * 3600
    if budget <= 0:
        raise ValueError("Active training budget must be positive")
    plan = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))["selected"]
    batch_size = plan["batch_size"]
    paired_per_batch = plan["paired_per_batch"]
    primary_per_batch = batch_size - paired_per_batch
    mode_path = output / "training_mode_override.json"
    if (output / "use_eager_recovery.json").exists():
        mode = "eager"
    elif mode_path.exists():
        mode = json.loads(mode_path.read_text(encoding="utf-8"))["mode"]
    else:
        mode = plan["mode"]
    data = PairedTrainingData(args.raw_cache, args.pairs, warm=True)
    model, config = widen(args.teacher, device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY))
    optimizer = optimizer_for(model, device)
    primary = BatchStream(len(data.training), primary_per_batch, SEED)
    paired = BatchStream(len(data.paired_rows), paired_per_batch, SEED + 137)
    rule = epoch_requirement(len(data.training), primary_per_batch)
    earliest = rule["first_eligible_update_per_arm"]
    settings = {"teacher": identity(args.teacher), "raw_training": identity(args.raw_cache / "raw_train.bin"),
                "raw_validation": identity(args.raw_cache / "raw_validation.bin"),
                "paired_targets": identity(args.pairs / "paired_targets.json"), "seed": SEED,
                "batch_size": batch_size, "paired_per_batch": paired_per_batch, "epoch_requirement": rule,
                "ranks": RANKS, "active_budget_seconds": budget, "ema_decay": EMA_DECAY, "schedule_version": SCHEDULE_VERSION,
                "loss": {**SUPERVISED, "bce_weight": BCE_WEIGHT, "bce_positive_weight": POSITIVE_BCE,
                         "kd_fingerprint_weight": FINGERPRINT_KD, "kd_summary_weight": SUMMARY_KD},
                "base_learning_rates": [BACKBONE_LR, ADAPTER_LR]}
    write_json(output / "rank_ledger.json", rank_ledger(model))
    status_path = output / "training_status.json"
    manager = VerifiedResume(output)
    early_output = output / "recovery_early"
    early_output.mkdir(exist_ok=True)
    early_metadata = early_output / "validation.json"
    best_early = json.loads(early_metadata.read_text(encoding="utf-8")) if early_metadata.exists() else None
    resume, from_file = manager.restore()
    steps, offset = 0, 0.0
    recovery = {"faults": 0, "recovered": 0, "recent": [], "lr_scale": 1.0}
    carryover_path = output / "budget_carryover.json"
    carryover = json.loads(carryover_path.read_text(encoding="utf-8")) if carryover_path.exists() else None
    if carryover is not None and resume is None:
        offset = carryover["prior_active_seconds"]
        recovery.update(carryover["numeric_counters"])
        print(f"Restarted primary training lineage from healthy warm weights; carrying {offset:.1f} spent active seconds", flush=True)
    if resume is not None:
        if resume["settings"] != settings:
            raise RuntimeError("Resume requires the original data, model, objective, and active training budget")
        steps, offset = resume["steps"], resume["active_seconds"]
        if resume["sampler"] != {"primary": primary.cursor(steps), "paired": paired.cursor(steps)}:
            raise RuntimeError("Persisted sampler cursor disagrees with optimizer progress")
        if resume["schedule"] != schedule(steps, offset, budget, primary.cursor(steps)[0]):
            raise RuntimeError("Persisted learning-rate schedule disagrees with active training time")
        model.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        ema.load_state_dict(resume["ema"], strict=True)
        torch.set_rng_state(resume["cpu_rng"])
        torch.cuda.set_rng_state(resume["gpu_rng"], device)
        recovery.update(resume.get("numeric_recovery", {}))
        del resume
        print(f"Resumed step {steps:,} from {from_file} after {offset / 3600:.3f} active hours", flush=True)
        if status_path.exists():
            progress = json.loads(status_path.read_text(encoding="utf-8"))
            if progress["settings"] == settings and progress["optimizer_steps"] >= steps:
                reported = min(budget, progress["active_training_seconds"])
                if reported > offset:
                    print(f"Preserved {reported - offset:.1f} active seconds from the last heartbeat", flush=True)
                    offset = reported
    if recovery.get("first_attempt_mode") != mode:
        recovery["first_attempt_mode"] = mode
        recovery["recent"] = []
    if mode == "eager_fp32":
        recovery["force_eager_fp32"] = True
    champion = output / "selected.ckpt"
    best = None
    if champion.exists():
        best = torch.load(champion, map_location="cpu", weights_only=True, mmap=True)["selection"]
        if best["step"] < earliest:
            raise RuntimeError("Stored candidate does not satisfy the primary epoch floor")
    forward = choose_forward(model, mode)
    mode_started = monotonic()
    start_step = steps
    recent = deque(maxlen=128)
    validation_path = output / "validation.jsonl"
    last_validation = None

    def active():
        return offset + monotonic() - mode_started

    def status(stage):
        used = active()
        result = {"stage": stage, "mode": "eager_fp32" if recovery.get("force_eager_fp32") else mode,
                  "settings": settings, "optimizer_steps": steps,
                  "primary_exposures": steps * primary_per_batch, "paired_exposures": steps * paired_per_batch,
                  "completed_primary_epochs": primary.cursor(steps)[0], "primary_passes": steps * primary_per_batch / len(data.training),
                  "active_training_seconds": used, "active_seconds_remaining": max(0, budget - used),
                  "previous_lineage_active_seconds": carryover["prior_active_seconds"] if carryover else 0,
                  "current_session_spectra_per_second": (steps - start_step) * batch_size / max(1, used - offset),
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                  "numeric_recovery": recovery,
                  "best": best, "mean_recent_loss": float(torch.stack(tuple(recent)).mean()) if recent else None}
        write_json(status_path, result)
        return result

    def snapshot(used):
        return {"settings": settings, "steps": steps, "active_seconds": used, "model": model.state_dict(),
                      "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                      "schedule": schedule(steps, used, budget, primary.cursor(steps)[0]),
                      "sampler": {"primary": primary.cursor(steps), "paired": paired.cursor(steps)},
                      "numeric_recovery": recovery,
                      "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state(device)}

    def checkpoint():
        manager.save(snapshot(active()))

    def validate():
        nonlocal best, best_early, last_validation
        if last_validation and last_validation["step"] == steps:
            return last_validation
        metrics = validation(ema.module, data, min(batch_size, 96), device)
        item = {"step": steps, "active_seconds": active(), "primary_exposures": steps * primary_per_batch,
                "completed_primary_epochs": primary.cursor(steps)[0], "validation": metrics, "eligible": steps >= earliest}
        if item["eligible"] and (best is None or metrics["tanimoto"] > best["validation"]["tanimoto"]):
            best = item
            atomic_save({"architecture": NATIVE_ARCHITECTURE, "backbone_config": config, "residual_width": RANKS,
                         "model": ema.module.state_dict(), "selection": best}, champion)
        if not item["eligible"] and (best_early is None or metrics["tanimoto"] > best_early["validation"]["tanimoto"]):
            snapshot_path = early_output / f"step_{steps}"
            snapshot_path.mkdir(exist_ok=True)
            VerifiedResume(snapshot_path).save(snapshot(active()))
            best_early = {**item, "recovery_checkpoint": str((snapshot_path / "resume.pt").resolve())}
            write_json(early_metadata, best_early)
        with validation_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item) + "\n")
        last_validation = item
        print(f"Widened validation | step {steps:,} | Tanimoto {metrics['tanimoto']:.5f} | "
              f"MIST rejected {metrics['mist_rejected']['tanimoto']:.5f} | primary epochs {item['completed_primary_epochs']}", flush=True)
        return item

    model.train()
    status("training")
    if (steps == 0 and not validation_path.exists()) or from_file is not None:
        validate()
    print(f"Training {mode} | batch {batch_size} ({primary_per_batch} primary) | first eligible step {earliest:,}", flush=True)
    next_log = monotonic()
    next_save = next_log + SAVE_SECONDS
    next_validation = next_log + (VALIDATE_SECONDS // 2 if from_file else VALIDATE_SECONDS)
    while active() < budget:
        scheduled = schedule(steps, active(), budget, primary.cursor(steps)[0])
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * scheduled["learning_rate_multiplier"] * recovery["lr_scale"]
        main_indices, paired_indices = primary.indices(steps), paired.indices(steps)
        batch = data.batch(main_indices, paired_indices, device)
        if mode not in {"eager", "eager_fp32"} and not recovery.get("force_eager_fp32") and (
                steps == start_step or steps % AUDIT_INTERVAL == 0):
            audit = gradient_audit(model, forward, batch, scheduled["teacher_multiplier"], device)
            with (output / "gradient_audits.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"step": steps, "mode": mode, **audit}) + "\n")
            if not audit["passed"]:
                recovery["force_eager_fp32"] = True
                print(f"Gradient parity audit fell outside bounds at update {steps + 1:,}; using eager FP32.", flush=True)
        try:
            loss = safe_update(model, forward, optimizer, batch, scheduled["teacher_multiplier"], device,
                               state=recovery, output=output, index=steps, primary=main_indices, paired=paired_indices)
        except NonfiniteStep as error:
            optimizer.zero_grad(set_to_none=True)
            checkpoint()
            status("numeric_recovery_exhausted")
            raise SystemExit(f"Numerical recovery exhausted without a new optimizer or EMA update: {error}") from error
        recent.append(loss)
        ema.update_parameters(model)
        steps += 1
        now = monotonic()
        if now >= next_log:
            progress = status("training")
            print(f"Widened step {steps:,} | {progress['primary_passes']:.3f} primary passes | "
                  f"{progress['current_session_spectra_per_second']:.0f} spectra/s | {progress['active_seconds_remaining'] / 3600:.2f} h remaining",
                  flush=True)
            next_log = now + 60
        if now >= next_validation or steps == earliest:
            validate()
            next_validation = monotonic() + VALIDATE_SECONDS
            next_save = now
        if now >= next_save:
            checkpoint()
            next_save = monotonic() + SAVE_SECONDS
    endpoint = validate()
    checkpoint()
    if best is None:
        status("minimum_epochs_unmet")
        raise RuntimeError(f"The active budget yielded {steps:,} updates; three full primary epochs need {earliest:,}")
    result = {**status("training_complete"), "selected": best, "endpoint": endpoint,
              "checkpoint": str(champion.resolve()), "checkpoint_bytes": champion.stat().st_size,
              "stored_learned_scalars": rank_ledger(model)["stored_learned_scalars"]}
    write_json(output / "training_report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=10.0)
    args = parser.parse_args()
    with run_lock(args.output / "training.lock"):
        legacy = legacy_owner(args.output / "experiment.pid")
        if legacy is not None and not child_of(legacy[0]):
            raise RunInUse(f"The existing experiment launcher (PID {legacy[0]}) is still running")
        workspace_compile_environment(args.output)
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(SEED)
        train(args, torch.device("cuda"))


if __name__ == "__main__":
    main()

"""Train and resume the two CASMI fingerprint models using time budgets."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mist.metrics import cosine_distance, fingerprint_loss
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .distill_expand import cached_mist, mist_adducts
from .encoder_validation import collect_predictions, fingerprint_report
from .expanded_encoder import EXPANDED_ARCHITECTURE, FORMULA_DROPOUT, ExpandedMIST, prune_teacher
from .finetune_data import SEED, write_json
from .finetune_mist import atomic_save, tensor_batch
from .mist_encoder import MistEncoder
from .mist_pilot import CLIP_NORM, LOSS_WEIGHTS, WEIGHT_DECAY
from .raw_spectra import open_cache, raw_adducts, raw_batch


EMA_DECAY = 0.999
VALIDATE_INTERVAL = 900
LOG_INTERVAL = 60
MARGIN = 0.01
STUDENT_FF_SIZE = 2304
DEFAULT_HOURS = {"distill": 3.0, "expand": 8.0}
LEARNING_RATES = {"distill": 3e-5, "expand": 1e-4}
DISTILLATION_WEIGHT = 0.50


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _append(path, result):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result) + "\n")


def _parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def _without_inputs(batch_fn, *, formula=False, peaks=False):
    def transform(cache, indices, device):
        batch, target = batch_fn(cache, indices, device)
        if formula:
            batch["formula"].zero_()
        if peaks:
            batch["padding"].fill_(True)
        return batch, target
    return transform


def _validation(model, records, names, batch_size, device, batch_fn, **kwargs):
    probabilities, target = collect_predictions(model, records, batch_size, device, batch_fn)
    return fingerprint_report(probabilities, target, names, **kwargs)


@dataclass
class Run:
    train: np.ndarray
    validation: np.memmap
    adducts: np.ndarray
    batch_fn: object
    model: torch.nn.Module
    metadata: dict
    files: dict
    teacher: torch.nn.Module | None = None
    teacher_validation: float | None = None
    cache_report: dict | None = None


def distill_inputs(args, device):
    report = _json(args.output / "teacher_comparison.json")
    selected = report["models"][report["selected"]]
    teacher_path = Path(selected["checkpoint"])
    teacher = MistEncoder(teacher_path, device).model
    config = _load(teacher_path)["config"]["model"]
    train = cached_mist(args.prior, "train")
    validation = cached_mist(args.prior, "validation")
    names = mist_adducts(validation)
    candidate_path = args.output / "student_initialization.json"
    if candidate_path.exists():
        initialization = _json(candidate_path)
        if initialization["teacher"] != _identity(teacher_path):
            raise RuntimeError("Student initialization used a different teacher checkpoint")
        retained_layers = initialization["retained_layers"]
    else:
        candidates = []
        for remove in range(config["peak_attn_layers"]):
            retained = [i for i in range(config["peak_attn_layers"]) if i != remove]
            model, _ = prune_teacher(teacher, config, retained, STUDENT_FF_SIZE)
            metric = _validation(model, validation, names, args.eval_batch_size, device, tensor_batch)
            candidates.append({"retained_layers": retained, "tanimoto": metric["tanimoto"]})
            del model
        retained_layers = max(candidates, key=lambda row: row["tanimoto"])["retained_layers"]
        write_json(candidate_path, {"teacher": _identity(teacher_path), "retained_layers": retained_layers,
                                    "candidates": candidates})
    student, student_config = prune_teacher(teacher, config, retained_layers, STUDENT_FF_SIZE)
    reduction = 1 - _parameters(student) / _parameters(teacher)
    if not 0.315 <= reduction <= 0.35:
        raise RuntimeError(f"Student parameter reduction is {reduction:.2%}")
    metadata = {"architecture": "mist_student", "config": {"model": student_config},
                "teacher": str(teacher_path.resolve()), "teacher_parameters": _parameters(teacher),
                "parameter_reduction": reduction, "retained_teacher_layers": retained_layers}
    files = {"teacher_checkpoint": _identity(teacher_path), "training_cache": _identity(args.prior / "train.bin"),
             "validation_cache": _identity(args.prior / "validation.bin")}
    return Run(train, validation, names, tensor_batch, student, metadata, files, teacher,
               selected["validation"]["tanimoto"], _json(args.prior / "train_cache.json"))


def expand_inputs(args, device):
    path = args.output / "student.ckpt"
    report = _json(args.output / "distill_report.json")
    if not report["within_teacher_margin"]:
        raise RuntimeError("The distilled checkpoint did not meet the 0.01 validation Tanimoto margin")
    warm = _load(path)
    encoder = MistEncoder(path, "cpu", payload=warm)
    student = encoder.materialize_for_inference().model
    config = {**warm["config"]["model"], "feedforward_size": student.encoder.peak_attn_layers[0].linear1.out_features}
    config.pop("shared_linears", None)
    cache_root = args.raw_cache or args.output
    preprocessing = _json(cache_root / "raw_vocabulary.json")
    train, train_report = open_cache(cache_root, "train")
    train = np.array(train, copy=True)
    validation, _ = open_cache(cache_root, "validation")
    expanded = ExpandedMIST(config, preprocessing, student).to(device)
    params_transferred = sum(value.numel() for name, value in student.state_dict().items()
                             if name.startswith(("decoder.", "encoder.intermediate_layer.",
                                                 "encoder.form_embedder_mod.", "encoder.peak_attn_layers."))
                             and not name.endswith((".bias_u", ".bias_v")))
    if _parameters(expanded) <= encoder.parameter_count:
        raise RuntimeError("Expanded model must have more parameters than the student")
    metadata = {"architecture": EXPANDED_ARCHITECTURE, "student_config": config, "preprocessing": preprocessing,
                "student_checkpoint": str(path.resolve()), "student_parameters": encoder.parameter_count,
                "student_materialized_parameters": _parameters(student),
                "transferred_tensor_values": params_transferred, "formula_dropout": FORMULA_DROPOUT}
    files = {"student_checkpoint": _identity(path), "training_cache": _identity(cache_root / "raw_train.bin"),
             "validation_cache": _identity(cache_root / "raw_validation.bin"),
             "preprocessing": _identity(cache_root / "raw_vocabulary.json")}
    return Run(train, validation, raw_adducts(validation), raw_batch, expanded, metadata, files, cache_report=train_report)


def _step(run, optimizer, indices, device, forward=None):
    batch, target = run.batch_fn(run.train, indices, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        probability, auxiliary = (run.model if forward is None else forward)(batch)
        if run.teacher is not None:
            with torch.no_grad():
                soft_probability, soft_auxiliary = run.teacher(batch)
    prediction = probability.float()
    intermediate = [value.float() for value in auxiliary["intermediate_predictions"]]
    loss, _ = fingerprint_loss(prediction, target, intermediate, **LOSS_WEIGHTS)
    if run.teacher is not None:
        distillation = cosine_distance(prediction, soft_probability.float()).mean()
        distillation += 0.10 * sum(cosine_distance(current, expected.float()).mean()
                                  for current, expected in zip(intermediate, soft_auxiliary["intermediate_predictions"], strict=True))
        loss = (1 - DISTILLATION_WEIGHT) * loss + DISTILLATION_WEIGHT * distillation
    loss.backward()
    torch.nn.utils.clip_grad_norm_(run.model.parameters(), CLIP_NORM, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def train(args, device, run):
    phase = args.phase
    budget = (args.hours if args.hours is not None else DEFAULT_HOURS[phase]) * 3600
    base_lr = LEARNING_RATES[phase]
    settings = {"phase": phase, "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
                "seconds_budget": budget, "ema_decay": EMA_DECAY, "learning_rate": base_lr, "seed": SEED,
                "device": str(device), "inputs": run.files, "stop_at_margin": args.stop_at_margin}
    if args.compile_backend != "eager":
        settings["compile_backend"] = args.compile_backend
    absolute_cutoff = datetime.fromisoformat(args.deadline) if args.deadline else None
    if absolute_cutoff is not None:
        if absolute_cutoff.tzinfo is None:
            raise ValueError("Absolute training cutoff must include a UTC offset")
        settings["deadline"] = absolute_cutoff.isoformat()
    if phase == "expand":
        settings["plateau_patience"] = args.plateau_patience
        settings["plateau_min_delta"] = args.plateau_min_delta
        settings["minimum_train_passes"] = 2
    model = run.model.train()
    forward = torch.compile(model, backend=args.compile_backend, dynamic=True) if args.compile_backend != "eager" else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=WEIGHT_DECAY,
                                  fused=device.type == "cuda")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY))
    checkpoint = args.output / ("student.ckpt" if phase == "distill" else "expanded.ckpt")
    status_path = args.output / f"{phase}_status.json"
    report_path = args.output / f"{phase}_report.json"
    resume_path = args.output / f"{phase}_resume.pt"
    backup_path = args.output / f"{phase}_resume_previous.pt"
    finished = _json(report_path) if report_path.exists() else None
    if finished and finished["settings"] == settings and checkpoint.exists():
        print(f"{phase} already completed at {finished['optimizer_steps']:,} optimizer steps.", flush=True)
        return
    best = None
    if checkpoint.exists():
        saved = _load(checkpoint)
        if saved["settings"]["inputs"] != settings["inputs"]:
            raise RuntimeError(f"Existing {phase} checkpoint used different input files")
        best = saved["selection"]
        del saved
    elapsed, steps, exposures, epoch, offset = 0.0, 0, 0, 0, 0
    resumed = False
    for path in (resume_path, backup_path):
        if not path.exists():
            continue
        try:
            state = _load(path)
        except (OSError, RuntimeError, EOFError) as error:
            print(f"Cannot read {path.name}: {error}", flush=True)
            continue
        old_settings = state["settings"]
        if any(old_settings.get(key) != value for key, value in settings.items()
               if key not in {"seconds_budget", "compile_backend"}):
            raise RuntimeError(f"Resume uses the original {phase} settings apart from time budget")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        elapsed, steps, exposures, epoch, offset = state["progress"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"], device)
        del state
        resumed = True
        print(f"Resumed {phase} at step {steps:,} after {elapsed / 3600:.2f} h.", flush=True)
        break
    if not resumed and best is not None:
        saved = _load(checkpoint)
        model.load_state_dict(saved["ema_model"])
        ema.module.load_state_dict(saved["ema_model"])
        ema.n_averaged.fill_(1)
        steps, exposures = best["optimizer_step"], best["spectrum_exposures"]
        epoch, offset = divmod(exposures, len(run.train))
        elapsed = _json(status_path)["training_seconds"] if status_path.exists() else 0.0
        del saved
        print(f"Recovered {phase} from selected weights with a fresh optimizer at step {steps:,}.", flush=True)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    start = monotonic()
    deadline = start + max(0, budget - elapsed)
    if absolute_cutoff is not None:
        wall_remaining = (absolute_cutoff - datetime.now(absolute_cutoff.tzinfo)).total_seconds()
        deadline = min(deadline, start + max(0, wall_remaining))
    losses = deque(maxlen=200)
    latest_validation = None
    validation_path = args.output / f"{phase}_validation.jsonl"
    plateau_best, plateaus = -math.inf, 0

    def record_plateau(validation):
        nonlocal plateau_best, plateaus
        if phase != "expand":
            return
        if validation["tanimoto"] >= plateau_best + settings["plateau_min_delta"]:
            plateau_best, plateaus = validation["tanimoto"], 0
        else:
            plateaus += 1

    if resumed and validation_path.exists():
        last_step = -1
        for entry in validation_path.read_text(encoding="utf-8").splitlines():
            item = json.loads(entry)
            value = item["optimizer_step"]
            if last_step < value <= steps:
                record_plateau(item["validation"])
                last_step = value

    def status(stage, latest=None):
        now = monotonic()
        used = elapsed + now - start
        duration = max(1e-3, used)
        result = {"stage": stage, "settings": settings, "training_seconds": used, "optimizer_steps": steps,
                  "spectrum_exposures": exposures, "usable_spectra": len(run.train),
                  "completed_passes": exposures / len(run.train), "seconds_remaining": max(0, deadline - now),
                  "spectra_per_second": exposures / duration, "parameters": _parameters(model)}
        if device.type == "cuda":
            result["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
        if best is not None:
            result["best_validation_tanimoto"] = best["validation"]["tanimoto"]
        if latest is not None:
            result["last_loss"] = latest
        if phase == "expand":
            result["validations_without_material_improvement"] = plateaus
        write_json(status_path, result)
        return result

    def validate():
        nonlocal best, latest_validation
        if latest_validation is not None and latest_validation["optimizer_step"] == steps:
            return latest_validation
        current = _validation(ema.module, run.validation, run.adducts, args.eval_batch_size, device, run.batch_fn)
        record_plateau(current)
        selection = {"optimizer_step": steps, "spectrum_exposures": exposures, "validation": current}
        improved = best is None or current["tanimoto"] > best["validation"]["tanimoto"]
        if improved:
            if phase == "expand":
                no_formula = _validation(ema.module, run.validation, run.adducts, args.eval_batch_size, device,
                                         _without_inputs(run.batch_fn, formula=True))
                blank_peaks = _validation(ema.module, run.validation, run.adducts, args.eval_batch_size, device,
                                           _without_inputs(run.batch_fn, peaks=True), threshold=current["threshold"])
                selection["validation_without_formula"] = no_formula
                selection["validation_without_peaks"] = blank_peaks
            atomic_save({**run.metadata, "settings": settings, "selection": selection,
                         "ema_model": ema.module.state_dict()}, checkpoint)
            best = selection
        _append(validation_path, {**selection, "selected": improved})
        print(f"{phase} validation | step {steps:,} | mean Tanimoto {current['tanimoto']:.5f} | "
              f"threshold {current['threshold']:g} | {'selected' if improved else 'retained previous'}", flush=True)
        latest_validation = selection
        return selection

    def save_resume():
        atomic_save({"settings": settings, "progress": (elapsed + monotonic() - start, steps, exposures, epoch, offset),
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                     "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state(device)
                     if device.type == "cuda" else None}, resume_path, backup=backup_path)

    def reached_margin():
        return (phase == "distill" and args.stop_at_margin and best is not None
                and best["optimizer_step"] > 0 and best["validation"]["tanimoto"] >= run.teacher_validation - MARGIN)

    def reached_plateau():
        return (phase == "expand" and settings["plateau_patience"] > 0
                and exposures >= settings["minimum_train_passes"] * len(run.train)
                and plateaus >= settings["plateau_patience"])

    print(f"{phase} | {_parameters(model):,} parameters | {len(run.train):,} usable train readings | "
          f"{len(run.validation):,} validation readings | {budget / 3600:g} h budget", flush=True)
    status("training")
    if best is None:
        validate()
    next_log, next_validation = monotonic(), monotonic() + VALIDATE_INTERVAL
    while monotonic() < deadline and not reached_margin() and not reached_plateau():
        order = np.random.default_rng(SEED + epoch).permutation(len(run.train))
        while offset < len(order) and monotonic() < deadline:
            fraction = (elapsed + monotonic() - start) / budget
            warmup = min(1, (steps + 30) / 500)
            decay = 0.2 + 0.8 * (1 + math.cos(math.pi * min(1, fraction))) / 2
            for group in optimizer.param_groups:
                group["lr"] = base_lr * warmup * decay
            indices = order[offset:offset + args.batch_size]
            losses.append(_step(run, optimizer, indices, device, forward))
            ema.update_parameters(model)
            steps += 1
            exposures += len(indices)
            offset += len(indices)
            now = monotonic()
            if now >= next_log:
                latest = torch.stack(tuple(losses)).mean().item()
                current = status("training", latest)
                _append(args.output / f"{phase}_progress.jsonl", current)
                print(f"{phase} | step {steps:,} | {exposures:,} exposures | loss {latest:.5f} | "
                      f"{current['spectra_per_second']:.1f} spectra/s | "
                      f"{current['seconds_remaining'] / 3600:.2f} h remaining", flush=True)
                next_log = now + LOG_INTERVAL
            if now >= next_validation:
                validate()
                save_resume()
                next_validation = monotonic() + VALIDATE_INTERVAL
                if reached_margin() or reached_plateau():
                    break
        if offset == len(order):
            epoch, offset = epoch + 1, 0
    sync()
    endpoint = validate()
    save_resume()
    final = {**status("checkpoint_ready"), **run.metadata, "checkpoint": str(checkpoint.resolve()),
             "train_cache": run.cache_report, "selected": best, "endpoint": endpoint,
             "stop_reason": "teacher_margin" if reached_margin() else "validation_plateau" if reached_plateau()
             else "time_budget"}
    final["unused_budget_seconds"] = final["seconds_remaining"]
    final["seconds_remaining"] = 0
    if phase == "distill":
        gap = run.teacher_validation - best["validation"]["tanimoto"]
        final.update(teacher_validation_tanimoto=run.teacher_validation, teacher_minus_student_tanimoto=gap,
                     maximum_teacher_margin=MARGIN,
                     within_teacher_margin=gap <= MARGIN and best["optimizer_step"] > 0,
                     distillation_weight=DISTILLATION_WEIGHT)
    write_json(report_path, final)
    write_json(status_path, final)
    print(f"{phase} complete | {checkpoint.name} | mean validation Tanimoto {best['validation']['tanimoto']:.5f}", flush=True)


def run_phase(args, device):
    if args.batch_size < 1 or args.eval_batch_size < 1 or (args.hours is not None and args.hours <= 0):
        raise ValueError("Batch sizes and a supplied time budget must be positive")
    if args.plateau_patience < 0 or args.plateau_min_delta < 0 or args.workers < 1:
        raise ValueError("Plateau settings must be nonnegative and worker count must be positive")
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if args.phase == "test":
        from .encoder_test import test
        test(args, device)
    else:
        run = distill_inputs(args, device) if args.phase == "distill" else expand_inputs(args, device)
        train(args, device, run)

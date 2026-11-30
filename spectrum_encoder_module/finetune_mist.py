"""Run the mixed-adduct MIST pilot or the timed local fine-tuning job."""

import argparse
from collections import deque
from copy import deepcopy
from itertools import batched
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mist.metrics import fingerprint_loss
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .finetune_data import NEGATIVE, SEED, init_worker, prepare_cache, split_dataset, write_json
from .metrics import THRESHOLDS, fingerprint_metrics
from .mist_encoder import MistEncoder, NEGATIVE_ADDUCT_INDEX
from .mist_pilot import CLIP_NORM, LEARNING_RATE, LOSS_WEIGHTS, WEIGHT_DECAY


EMA_DECAY = 0.9995
CHECKPOINT_INTERVAL = 900
LOG_INTERVAL = 60
GATE_POSITIVE_LOSS = 0.02
GATE_NEGATIVE_COVERAGE = 0.50
MAX_IDENTICAL_FINGERPRINT_FRACTION = 0.20
MIN_SPECTRUM_RESPONSE_FRACTION = 0.50
PROBABILITY_CHANGE_TOLERANCE = 1e-5


def tensor_batch(cache, indices, device):
    rows = cache[indices]
    lengths = rows["length"].astype(np.int64)
    width = int(lengths.max())
    ions = np.where(np.arange(width) < lengths[:, None], rows["ion"][:, None], 0)
    batch = {
        "form_vec": rows["forms"][:, :width].astype(np.float32),
        "intens": rows["intens"][:, :width].copy(order="C"),
        "types": rows["types"][:, :width].astype(np.int64),
        "ion_vec": ions.astype(np.int64),
        "num_peaks": lengths,
        "instruments": rows["instrument"].astype(np.int64),
    }
    target = np.unpackbits(rows["target"], axis=1).astype(np.float32)
    return ({name: torch.as_tensor(value, device=device) for name, value in batch.items()},
            torch.as_tensor(target, device=device))


def formula_only_batch(cache, indices, device):
    batch, target = tensor_batch(cache, indices, device)
    rows = torch.arange(len(target), device=device)
    precursor = batch["num_peaks"] - 1
    for key in ("form_vec", "intens", "types", "ion_vec"):
        batch[key] = batch[key][rows, precursor].unsqueeze(1)
    batch["num_peaks"].fill_(1)
    return batch, target


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                             weight_decay=WEIGHT_DECAY, fused=True)


def train_step(model, optimizer, cache, indices, device):
    batch, target = tensor_batch(cache, indices, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        probability, auxiliary = model(batch)
    loss, _ = fingerprint_loss(
        probability.float(), target,
        [prediction.float() for prediction in auxiliary["intermediate_predictions"]],
        **LOSS_WEIGHTS,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def pattern_diversity(binary):
    _, frequencies = np.unique(np.packbits(binary, axis=1), axis=0, return_counts=True)
    return {"distinct": len(frequencies), "largest_group_fraction": float(frequencies.max() / len(binary))}


def spectrum_response(cache, probabilities):
    """Compare different fragment observations with the same formula and adduct."""
    unmatched = {}
    changes = []
    for index, row in enumerate(cache):
        length = row["length"]
        key = (row["forms"][length - 1].tobytes(), int(row["ion"]))
        previous = unmatched.get(key)
        if previous is None:
            unmatched[key] = index
            continue
        other = cache[previous]
        if (length == other["length"] and np.array_equal(row["forms"], other["forms"])
                and np.array_equal(row["intens"], other["intens"])):
            continue
        changes.append(float(np.max(np.abs(probabilities[index] - probabilities[previous]))))
        del unmatched[key]
    return {
        "same_formula_and_adduct_pairs": len(changes),
        "fraction_with_probability_change": float(np.mean(np.asarray(changes) > PROBABILITY_CHANGE_TOLERANCE))
        if changes else None,
        "median_largest_probability_change": float(np.median(changes)) if changes else None,
        "probability_tolerance": PROBABILITY_CHANGE_TOLERANCE,
    }


@torch.inference_mode()
def validate(model, cache, batch_size, device):
    model.eval()
    probabilities, targets = [], []
    for start in range(0, len(cache), batch_size):
        batch, target = tensor_batch(cache, slice(start, start + batch_size), device)
        probability, _ = model(batch)
        probabilities.append(probability.cpu().numpy())
        targets.append(target.cpu().numpy().astype(bool))
    probability = np.concatenate(probabilities)
    target = np.concatenate(targets)
    if not np.isfinite(probability).all():
        raise RuntimeError("Validation found nonfinite MIST probabilities")
    negative = cache["ion"] == NEGATIVE_ADDUCT_INDEX
    if not negative.any() or negative.all():
        raise RuntimeError("Validation requires usable spectra from both adduct groups")
    response = spectrum_response(cache, probability)

    sweep = []
    for threshold in THRESHOLDS:
        binary = probability >= threshold
        positive_metrics = fingerprint_metrics(binary[~negative], target[~negative])
        negative_metrics = fingerprint_metrics(binary[negative], target[negative])
        positive_patterns = pattern_diversity(binary[~negative])
        negative_patterns = pattern_diversity(binary[negative])
        diverse = (
            max(positive_patterns["largest_group_fraction"], negative_patterns["largest_group_fraction"])
            <= MAX_IDENTICAL_FINGERPRINT_FRACTION
        )
        sweep.append({
            "threshold": threshold, "original_adducts": positive_metrics, "negative_adduct": negative_metrics,
            "balanced_tanimoto": (positive_metrics["tanimoto"] + negative_metrics["tanimoto"]) / 2,
            "original_adduct_patterns": positive_patterns, "negative_adduct_patterns": negative_patterns,
            "diverse": diverse,
        })
    selectable = [entry for entry in sweep if entry["diverse"]]
    return {
        **max(selectable or sweep, key=lambda item: item["balanced_tanimoto"]),
        "original_adduct_only_threshold": max(
            sweep, key=lambda item: item["original_adducts"]["tanimoto"],
        )["threshold"],
        "original_adduct_spectra": int((~negative).sum()),
        "negative_adduct_spectra": int(negative.sum()),
        "spectrum_response": response,
        "spectrum_sensitive": response["same_formula_and_adduct_pairs"] >= 10
        and response["fraction_with_probability_change"] >= MIN_SPECTRUM_RESPONSE_FRACTION,
        "threshold_sweep": sweep,
    }


def model_envelope(checkpoint, model):
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return {"config": source["config"], "ema_model": model.state_dict()}


def atomic_save(value, path, backup=None):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    if backup is not None and path.exists():
        path.replace(backup)
    temporary.replace(path)


def run_pilot(args, device):
    split_dataset(args.data, args.output, args.workers)
    pilot, pilot_cache = prepare_cache(
        args.data, args.output, "pilot", args.workers, np.load(args.output / "pilot_rows.npy"),
    )
    validation, validation_cache = prepare_cache(
        args.output / "validation.parquet", args.output, "validation", args.workers,
    )
    model = MistEncoder(args.checkpoint, device).model
    optimizer = optimizer_for(model)
    before = validate(model, validation, args.batch_size, device)
    print(f"Pilot baseline Tanimoto · positive {before['original_adducts']['tanimoto']:.4f} · "
          f"[M-H]- {before['negative_adduct']['tanimoto']:.4f}", flush=True)
    model.train()
    rng = np.random.default_rng(SEED + 1)
    batch_losses = []
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    for _ in range(args.pilot_epochs):
        for indices in batched(rng.permutation(len(pilot)), args.batch_size):
            loss = train_step(model, optimizer, pilot, np.asarray(indices), device)
            batch_losses.append(loss)
            step = len(batch_losses)
            if step == 1 or step % 40 == 0:
                print(f"Pilot | step {step:,} | loss {loss.item():.4f}", flush=True)
    torch.cuda.synchronize()
    seconds = monotonic() - started
    after = validate(model, validation, args.batch_size, device)

    matched_threshold = next(item for item in before["threshold_sweep"]
                             if item["threshold"] == after["threshold"])
    positive_difference = after["original_adducts"]["tanimoto"] - matched_threshold["original_adducts"]["tanimoto"]
    negative_difference = after["negative_adduct"]["tanimoto"] - matched_threshold["negative_adduct"]["tanimoto"]
    negative_count = pilot_cache["usable_by_adduct"].get(NEGATIVE, 0)
    negative_skips = sum(n for reason, n in pilot_cache["skip_counts"].items() if reason.startswith("negative:"))
    negative_coverage = negative_count / max(1, negative_count + negative_skips)
    passed = (
        negative_coverage >= GATE_NEGATIVE_COVERAGE
        and positive_difference >= -GATE_POSITIVE_LOSS
        and negative_difference > 0
        and after["diverse"]
        and after["spectrum_sensitive"]
    )
    result = {
        "passed": passed, "initial_checkpoint": str(args.checkpoint.resolve()),
        "seed": SEED, "batch_size": args.batch_size, "optimizer_steps": len(batch_losses),
        "passes": args.pilot_epochs, "spectrum_exposures": len(pilot) * args.pilot_epochs,
        "learning_rate": LEARNING_RATE, "seconds": seconds,
        "spectra_per_second": len(pilot) * args.pilot_epochs / seconds,
        "mean_batch_loss": torch.stack(batch_losses).mean().item(),
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "pilot_cache": pilot_cache, "validation_cache": validation_cache,
        "negative_coverage": negative_coverage, "before": before, "after": after,
        "same_threshold_deltas": {"threshold": after["threshold"], "positive": positive_difference,
                                  "negative": negative_difference},
        "pilot_gate": {"maximum_positive_tanimoto_loss": GATE_POSITIVE_LOSS,
                       "minimum_negative_coverage": GATE_NEGATIVE_COVERAGE,
                       "negative_tanimoto_must_improve": True,
                       "maximum_identical_fingerprint_fraction": MAX_IDENTICAL_FINGERPRINT_FRACTION,
                       "minimum_same_formula_spectrum_response": MIN_SPECTRUM_RESPONSE_FRACTION},
    }
    write_json(args.output / "pilot_report.json", result)
    print(f"Pilot {'passed' if passed else 'needs review'} | {result['spectrum_exposures']:,} spectra in {seconds:.1f}s | "
          f"Tanimoto deltas positive {positive_difference:+.4f}, [M-H]- {negative_difference:+.4f}", flush=True)


def run_full(args, device):
    pilot = json.loads((args.output / "pilot_report.json").read_text(encoding="utf-8"))
    if not pilot["passed"] or pilot["initial_checkpoint"] != str(args.checkpoint.resolve()):
        raise RuntimeError("A passing pilot with this initial checkpoint is required")

    split = split_dataset(args.data, args.output, args.workers)
    cache, cache_report = prepare_cache(
        args.data, args.output, "train", args.workers, np.load(args.output / "train_rows.npy"),
    )
    validation, _ = prepare_cache(args.output / "validation.parquet", args.output, "validation", args.workers)
    model = MistEncoder(args.checkpoint, device).model.train()
    optimizer = optimizer_for(model)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY))
    resume_path = args.output / "resume.pt"
    previous_resume = args.output / "resume_previous.pt"
    checkpoint = args.output / "mist_finetuned.ckpt"
    settings = {"batch_size": args.batch_size, "seconds_budget": args.hours * 3600,
                "learning_rate": LEARNING_RATE, "ema_decay": EMA_DECAY, "seed": SEED}
    elapsed, steps, exposures, epoch, offset = 0, 0, 0, 0, 0
    state = None
    for candidate in (resume_path, previous_resume):
        if not candidate.exists():
            continue
        try:
            state = torch.load(candidate, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError) as error:
            print(f"Cannot read {candidate}: {error}", flush=True)
            continue
        break
    if state is not None:
        if state["settings"] != settings:
            raise RuntimeError(f"Resume requires the original training settings: {state['settings']}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        elapsed, steps, exposures, epoch, offset = state["progress"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state
        print(f"Resumed after {elapsed:.1f} seconds and {exposures:,} spectrum exposures.", flush=True)

    best = None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        best = saved["selection"]
        if steps == 0:
            previous_status = json.loads((args.output / "training_status.json").read_text(encoding="utf-8"))
            if previous_status["settings"] != settings:
                raise RuntimeError("Weights-only recovery requires the original training settings")
            model.load_state_dict(saved["ema_model"])
            ema.module.load_state_dict(saved["ema_model"])
            ema.n_averaged.fill_(1)
            steps = best["optimizer_step"]
            exposures = best["spectrum_exposures"]
            epoch, offset = divmod(exposures, len(cache))
            elapsed = previous_status["training_seconds"]
            recovery = {"recovered_optimizer_step": steps, "recovered_spectrum_exposures": exposures,
                        "elapsed_seconds_before_recovery": elapsed, "optimizer_state": "reset"}
            write_json(args.output / "crash_recovery.json", recovery)
            print(f"Recovered EMA weights from step {steps:,} with a fresh optimizer; "
                  f"{elapsed:.1f} seconds of training already used.", flush=True)
        del saved

    print(f"Timed training | {len(cache):,}/{split['selected_train_rows']:,} usable spectra | "
          f"{settings['seconds_budget'] / 3600:g} hours.", flush=True)
    started = monotonic()
    deadline = started + max(0, settings["seconds_budget"] - elapsed)
    next_log, next_save = started, started + CHECKPOINT_INTERVAL
    recent_losses = deque(maxlen=200)

    def status(stage, latest=None):
        now_elapsed = elapsed + monotonic() - started
        result = {
            "stage": stage, "settings": settings, "training_seconds": now_elapsed,
            "optimizer_steps": steps, "spectrum_exposures": exposures, "usable_spectra": len(cache),
            "completed_passes": exposures / len(cache), "seconds_remaining": max(0, deadline - monotonic()),
            "spectra_per_second": exposures / max(1, now_elapsed),
        }
        if latest is not None:
            result["last_loss"] = latest
        write_json(args.output / "training_status.json", result)
        return result

    def validate_and_select():
        nonlocal best
        current = validate(ema.module, validation, args.batch_size, device)
        selection = {"optimizer_step": steps, "spectrum_exposures": exposures, "validation": current}
        improved = (
            current["diverse"] and current["spectrum_sensitive"]
            and (best is None or current["balanced_tanimoto"] > best["validation"]["balanced_tanimoto"])
        )
        if improved:
            atomic_save({**model_envelope(args.checkpoint, ema.module), "selection": selection}, checkpoint)
            best = selection
        with (args.output / "validation_progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**selection, "selected": improved}) + "\n")
        print(f"Validation | step {steps:,} | balanced Tanimoto {current['balanced_tanimoto']:.4f} "
              f"| threshold {current['threshold']} | {'selected' if improved else 'earlier checkpoint retained'}",
              flush=True)
        return current

    status("training")
    while monotonic() < deadline:
        order = np.random.default_rng(SEED + epoch).permutation(len(cache))
        while offset < len(cache) and monotonic() < deadline:
            indices = order[offset:offset + args.batch_size]
            loss = train_step(model, optimizer, cache, indices, device)
            ema.update_parameters(model)
            recent_losses.append(loss)
            steps += 1
            exposures += len(indices)
            offset += len(indices)
            now = monotonic()
            if now >= next_log:
                average = torch.stack(tuple(recent_losses)).mean().item()
                log = status("training", average)
                with (args.output / "training_progress.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(log) + "\n")
                print(f"Step {steps:,} | {exposures:,} exposures | loss {average:.4f} | "
                      f"{log['seconds_remaining'] / 3600:.2f} h remaining", flush=True)
                next_log = now + LOG_INTERVAL
            if now >= next_save:
                validate_and_select()
                atomic_save({
                    "settings": settings,
                    "progress": (elapsed + monotonic() - started, steps, exposures, epoch, offset),
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                    "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state(),
                }, resume_path, backup=previous_resume)
                next_save = monotonic() + CHECKPOINT_INTERVAL
        if offset == len(cache):
            epoch, offset = epoch + 1, 0
    torch.cuda.synchronize()
    final = status("validating_and_saving")
    endpoint = validate_and_select()
    if best is None:
        raise RuntimeError("Training completed without a spectrum-sensitive checkpoint")
    calibrated = best["validation"]
    report = {**final, "stage": "checkpoint_ready", "initial_checkpoint": str(args.checkpoint.resolve()),
              "checkpoint": str(checkpoint.resolve()), "train_cache": cache_report, "validation": calibrated,
              "selected_optimizer_step": best["optimizer_step"],
              "selected_spectrum_exposures": best["spectrum_exposures"],
              "endpoint_validation": endpoint,
              "precision": "BF16 autocast / FP32 master weights and loss", "loss_weights": LOSS_WEIGHTS,
              "weight_decay": WEIGHT_DECAY, "gradient_clip_norm": CLIP_NORM}
    write_json(args.output / "training_report.json", report)
    write_json(args.output / "training_status.json", report)
    print(f"Checkpoint ready | {checkpoint} | threshold {calibrated['threshold']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("mist_msg_noaug.ckpt"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pilot-epochs", type=int, default=1)
    parser.add_argument("--hours", type=float, default=9)
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1 or args.pilot_epochs < 1 or args.hours <= 0:
        parser.error("workers, batch size, pilot epochs, and hours must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    init_worker()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Fine-tuning requires CUDA with native BF16 support")
    (run_pilot if args.phase == "pilot" else run_full)(args, torch.device("cuda"))


if __name__ == "__main__":
    main()

"""Train a formula-blind local mass-bin fingerprint encoder on CPU."""

import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from SMILES_decoder_module.fingerprint import FP_BITS
from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import SEED, write_json
from .finetune_mist import atomic_save
from .raw_spectra import CATEGORIES, RAW_DTYPE, open_cache, raw_adducts


BIN_WIDTH = 0.5
BINS = 4098
EMBEDDING_WIDTH = 96
HIDDEN_WIDTH = 384
LEARNING_RATE = 8e-4
POSITIVE_WEIGHT = 12.0
MASS_COLUMNS = (0, 1)


def peak_bag_batch(rows, device, *, blank_peaks=False):
    width = int(rows["length"].max())
    intensities = rows["intensity"][:, :width].astype(np.float32)
    valid = np.arange(width)[None, :] < rows["length"][:, None]
    intensities *= valid
    if blank_peaks:
        intensities.fill(0)
    mz = rows["mz"][:, :width].copy(order="C")
    numeric = rows["numeric"].copy(order="C")
    neutral_loss = numeric[:, :1] * 1000 - mz
    valid_loss = (neutral_loss >= 0) & (numeric[:, 1:2] > 0)
    normalizer = np.maximum(1, intensities.sum(axis=1, keepdims=True)) ** 0.5
    importance = np.stack((intensities / normalizer, intensities * valid_loss / normalizer), axis=1)
    fractional = np.clip(np.stack((mz, neutral_loss), axis=1) / BIN_WIDTH, 0, BINS - 2)
    lower = fractional.astype(np.int64)
    remainder = fractional - lower
    indices = np.concatenate((lower, lower + 1), axis=2)
    weights = np.concatenate((importance * (1 - remainder), importance * remainder), axis=2).astype(np.float32)
    arrays = {"indices": indices, "weights": weights, "numeric": numeric,
              "categories": rows["categories"].astype(np.int64)}
    return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}


def tensor_batch(cache, indices, device, *, blank_peaks=False):
    rows = cache[indices]
    target = np.unpackbits(rows["target"], axis=1).astype(np.float32)
    return peak_bag_batch(rows, device, blank_peaks=blank_peaks), torch.as_tensor(target, device=device)


class PeakBagFingerprint(nn.Module):
    def __init__(self, preprocessing, *, spectrum_only=False):
        super().__init__()
        self.spectrum_only = spectrum_only
        self.local = nn.ModuleList(nn.EmbeddingBag(BINS, EMBEDDING_WIDTH, mode="sum")
                                   for _ in (MASS_COLUMNS[:1] if spectrum_only else MASS_COLUMNS))
        self.categories = nn.ModuleList(
            nn.Embedding(max(preprocessing["vocab"][name].values(), default=1) + 1, 16)
            for name in (() if spectrum_only else CATEGORIES)
        )
        stem_width = EMBEDDING_WIDTH if spectrum_only else 2 * EMBEDDING_WIDTH + 4 + 16 * len(CATEGORIES)
        self.stem = nn.Sequential(nn.LayerNorm(stem_width), nn.Linear(stem_width, HIDDEN_WIDTH), nn.GELU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(HIDDEN_WIDTH), nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH),
                                                 nn.GELU(), nn.Dropout(0.1), nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH))
                                    for _ in range(2))
        self.output = nn.Sequential(nn.LayerNorm(HIDDEN_WIDTH), nn.Linear(HIDDEN_WIDTH, FP_BITS))
        nn.init.constant_(self.output[-1].bias, -3.5)
        for layer in self.local:
            nn.init.normal_(layer.weight, std=0.12)
        for layer in self.categories:
            nn.init.normal_(layer.weight, std=0.12)

    def logits(self, batch):
        dense = [embedding(batch["indices"][:, index].contiguous(),
                           per_sample_weights=batch["weights"][:, index].contiguous())
                 for index, embedding in enumerate(self.local)]
        if self.spectrum_only:
            hidden = self.stem(dense[0])
        else:
            categories = [embedding(batch["categories"][:, index]) for index, embedding in enumerate(self.categories)]
            hidden = self.stem(torch.cat((*dense, batch["numeric"], *categories), dim=1))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output(hidden)

    def forward(self, batch):
        return self.logits(batch).sigmoid(), {}


def load_peak_bag(payload, device):
    model = PeakBagFingerprint(payload["preprocessing"], spectrum_only=payload.get("spectrum_only", False))
    model.load_state_dict(payload["state"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_peak_bag(model, features, device):
    rows = np.asarray(list(features), dtype=RAW_DTYPE)
    predictions, _ = model(peak_bag_batch(rows, device))
    return predictions.cpu().numpy()


def _data_identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def train(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    train_cache, _ = open_cache(args.raw_cache, "train")
    validation, _ = open_cache(args.raw_cache, "validation")
    names = raw_adducts(validation)
    preprocessing = json.loads((args.raw_cache / "raw_vocabulary.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    model = PeakBagFingerprint(preprocessing, spectrum_only=args.spectrum_only)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4, foreach=True)
    positive_weight = torch.tensor(POSITIVE_WEIGHT)
    settings = {"batch_size": args.batch_size, "seed": SEED, "learning_rate": LEARNING_RATE,
                "train_cache": _data_identity(args.raw_cache / "raw_train.bin"),
                "validation_cache": _data_identity(args.raw_cache / "raw_validation.bin"),
                "preprocessing": _data_identity(args.raw_cache / "raw_vocabulary.json")}
    if args.spectrum_only:
        settings["spectrum_only"] = True
    checkpoint = args.output / "peak_bag.ckpt"
    resume = args.output / "resume.pt"
    status_path = args.output / "status.json"
    report_path = args.output / "validation.jsonl"
    epoch = offset = steps = exposures = 0
    material_best = -1.0
    stale = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise RuntimeError("Resume requires the original batch size and cache files")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, offset, steps, exposures = state["progress"]
        if state.get("phase") == args.phase:
            material_best, stale = state.get("plateau", (-1.0, 0))
        torch.set_rng_state(state["rng"])
    best = torch.load(checkpoint, map_location="cpu", weights_only=True)["validation"] if checkpoint.exists() else None
    if material_best < 0 and best is not None:
        material_best = best["validation"]["tanimoto"]
    began = monotonic()
    deadline = began + args.minutes * 60
    if args.deadline:
        cutoff = datetime.fromisoformat(args.deadline)
        if cutoff.tzinfo is None:
            raise ValueError("Auxiliary deadline must include a UTC offset")
        deadline = min(deadline, began + (cutoff - datetime.now(cutoff.tzinfo)).total_seconds())
    init_exposures = exposures
    recent = deque(maxlen=50)
    last_validated_step = None

    def report_status(stage, stop_reason=None):
        elapsed = monotonic() - began
        status = {"stage": stage, "phase": args.phase, "settings": settings,
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "optimizer_steps": steps, "spectrum_exposures": exposures, "passes": exposures / len(train_cache),
                  "wall_seconds_this_run": elapsed, "throughput_this_run": (exposures - init_exposures) / max(1, elapsed),
                  "peak_bag_best": best, "cpu_threads": args.threads, "last_loss": float(np.mean(recent)) if recent else None,
                  "checks_without_material_improvement": stale, "stop_reason": stop_reason}
        write_json(status_path, status)
        return status

    def validate():
        nonlocal best, material_best, stale, last_validated_step
        if last_validated_step == steps:
            return
        probability, target = collect_predictions(model, validation, args.eval_batch_size, device, tensor_batch)
        calibrated = fingerprint_report(probability, target, names)

        def blank(cache, indices, device):
            return tensor_batch(cache, indices, device, blank_peaks=True)

        blank_probability, _ = collect_predictions(model, validation, args.eval_batch_size, device, blank)
        background = fingerprint_report(blank_probability, target, names, threshold=calibrated["threshold"])
        entry = {"step": steps, "exposures": exposures, "validation": calibrated, "blank_peaks": background,
                 "peaks_delta": calibrated["tanimoto"] - background["tanimoto"]}
        if calibrated["tanimoto"] >= material_best + args.min_delta:
            material_best, stale = calibrated["tanimoto"], 0
        else:
            stale += 1
        if steps and (best is None or calibrated["tanimoto"] > best["validation"]["tanimoto"]):
            best = entry
            atomic_save({"architecture": "peak_bag", "preprocessing": preprocessing,
                         "spectrum_only": args.spectrum_only, "state": model.state_dict(), "validation": entry}, checkpoint)
        with report_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        print(f"Peak-bag validation | step {steps:,} | true {calibrated['tanimoto']:.5f} | "
              f"blank {background['tanimoto']:.5f} | delta {entry['peaks_delta']:+.5f}", flush=True)
        last_validated_step = steps
        model.train()

    def save_progress():
        atomic_save({"settings": settings, "progress": (epoch, offset, steps, exposures), "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(), "phase": args.phase,
                     "plateau": (material_best, stale)}, resume)

    def reached_plateau():
        return (args.phase == "full" and exposures >= args.min_passes * len(train_cache) and stale >= args.patience)

    if steps == 0:
        validate()
    model.train()
    next_log = monotonic()
    next_validation = monotonic() + args.validate_every
    while monotonic() < deadline and not reached_plateau():
        order = np.random.default_rng(SEED + epoch).permutation(len(train_cache))
        while offset < len(order) and monotonic() < deadline:
            indices = order[offset:offset + args.batch_size]
            batch, target = tensor_batch(train_cache, indices, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.logits(batch)
            probability = logits.sigmoid()
            cosine = (1 - F.cosine_similarity(probability, target, dim=1)).mean()
            bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight)
            loss = 0.65 * cosine + 0.35 * bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            recent.append(loss.item())
            steps += 1
            offset += len(indices)
            exposures += len(indices)
            now = monotonic()
            if now >= next_log:
                status = report_status("training")
                print(f"Peak-bag CPU | step {steps:,} | {exposures:,} exposures | "
                      f"{status['throughput_this_run']:.0f} spectra/s | loss {status['last_loss']:.4f}", flush=True)
                next_log = now + 60
            if now >= next_validation:
                validate()
                save_progress()
                next_validation = monotonic() + args.validate_every
                if reached_plateau():
                    break
        if offset == len(order):
            epoch, offset = epoch + 1, 0
    validate()
    save_progress()
    report_status("training_complete", "validation_plateau" if reached_plateau() else "time_budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--eval-batch-size", default=256, type=int)
    parser.add_argument("--validate-every", default=180, type=float)
    parser.add_argument("--minutes", default=16, type=float)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--deadline")
    parser.add_argument("--min-passes", type=int, default=4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--spectrum-only", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.eval_batch_size, args.validate_every, args.minutes) <= 0:
        parser.error("Training dimensions and time limits must be positive")
    if args.phase == "full" and (args.validate_every < 900 or args.min_passes < 3 or args.patience < 1 or args.min_delta <= 0):
        parser.error("Full runs require at least 15 minutes per check, three passes, and positive plateau settings")
    train(args)


if __name__ == "__main__":
    main()

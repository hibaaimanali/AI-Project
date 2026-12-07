"""Train and compare 48-peak MIST and DreaMS on the saved CASMI split."""

import argparse
from contextlib import nullcontext
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from mist.metrics import soft_tanimoto_distance
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from SMILES_decoder_module.fingerprint import FP_BITS
from .artifacts.kaggle_mist_smoke.rehearse_data import RECORD, encode
from .data import PEAK_COLUMNS
from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import LABEL, _project_rows, init_worker, write_json
from .finetune_mist import atomic_save
from .native_mist import MAX_PEAKS, NATIVE_ARCHITECTURE, NativeSpectrumMist, feature_batch
from .native_mist_data import identity
from .wide_native_lock import run_lock
from .wide_native_model import optimizer_for
from .wide_native_train import BatchStream


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "spectrum_encoder_module" / "artifacts"
DATA = ROOT / "enveda-CASMI26-molecule-id-mass-spectra" / "train.parquet"
SPLITS = ARTIFACTS / "mist_distill_expand" / "splits"
LOCAL_MIST = ARTIFACTS / "mist_local_soft_tanimoto_14h"
METADATA = np.dtype([("precursor", np.float32), ("adduct", np.uint16)])
SEED = 825


class PeakMist(NativeSpectrumMist):
    def __init__(self, payload, adduct_count):
        super().__init__(payload["backbone_config"], payload["residual_width"])
        self.load_state_dict(payload["model"])
        width = self.cls.shape[-1]
        self.precursor_projection = nn.Linear(2, width, bias=False)
        self.loss_projection = nn.Linear(2, width, bias=False)
        self.adduct_embedding = nn.Embedding(adduct_count + 1, width, padding_idx=0)
        for layer in (self.precursor_projection, self.loss_projection, self.adduct_embedding):
            nn.init.zeros_(layer.weight)

    def _spectral_tokens(self, mz, intensity, padding, precursor, adduct):
        known = precursor > 0
        context = self.precursor_projection(torch.stack((precursor / 1000, known), dim=1))
        context = (context + self.adduct_embedding(adduct))[:, None, :]
        gap = (precursor[:, None] - mz).masked_fill(~known[:, None] | padding, 0)
        loss = self.loss_projection(torch.stack((gap / 1000, gap.sign() * gap.abs().log1p() / 10), dim=-1))
        projected = self._project_peaks(mz, intensity) + context + loss
        return self._attention_inputs(mz, intensity, padding, projected, self.cls + context, MAX_PEAKS)


class DreamsFingerprint(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        self.backbone = torch.jit.load(str(checkpoint), map_location=device)
        # The exported model creates a normalization tensor using this serialized device.
        self.backbone.backbone._device = device
        self.backbone.eval()
        self.head = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 1024), nn.GELU(),
                                  nn.Linear(1024, FP_BITS))
        nn.init.constant_(self.head[-1].bias, -4.6)

    def forward(self, batch):
        mz, intensity, padding, precursor, _ = batch
        # DreaMS expects base-peak-relative intensity and a prepended precursor.
        order = mz.masked_fill(padding, torch.inf).argsort(dim=1)
        peaks = torch.stack((mz.gather(1, order), intensity.gather(1, order).square()), dim=-1)
        peak = torch.stack((precursor, torch.full_like(precursor, 1.1)), dim=-1)
        with torch.no_grad():
            embedding = self.backbone(torch.cat((peak[:, None, :], peaks), dim=1))
        return self.head(embedding).float().sigmoid(), {}


def prepare(output):
    manifest = output / "data.json"
    plan = json.loads((SPLITS / "split.json").read_text())
    stat = DATA.stat()
    if (stat.st_size, stat.st_mtime_ns) != (plan["bytes"], plan["modified_ns"]):
        raise ValueError("CASMI parquet identity differs from the saved split")
    cache_paths = {name: LOCAL_MIST / "data" / f"{name}.npy" for name in ("train", "validation")}
    indexes = {name: SPLITS / f"{name}_rows.npy" for name in ("train", "validation", "test")}
    settings = {path.name if path.parent == SPLITS else str(path): identity(path)
                for path in (DATA, *indexes.values(), *cache_paths.values())}
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["inputs"] != settings:
            raise ValueError("Prepared benchmark cache belongs to different inputs")
        return saved["adducts"]

    adducts = {}
    for name, index_path in indexes.items():
        indices = np.load(index_path, allow_pickle=False)
        if indices.shape != (plan[name],) or np.any(indices[1:] <= indices[:-1]):
            raise ValueError(f"Invalid {name} split indices")
        columns = ["precursor_mz", "adduct"]
        if name == "test":
            columns += [*PEAK_COLUMNS, LABEL]
            test_records = []
        else:
            cache = np.load(cache_paths[name], mmap_mode="r", allow_pickle=False)
            if cache.shape != indices.shape or cache.dtype != RECORD:
                raise ValueError(f"Invalid {name} cached peaks or fingerprints")
        metadata = np.empty(len(indices), dtype=METADATA)
        offset = 0
        for table in _project_rows(DATA, indices, columns):
            end = offset + len(table)
            precursor = table["precursor_mz"].to_numpy()
            metadata["precursor"][offset:end] = np.where(np.isfinite(precursor) & (precursor > 0), precursor, 0)
            labels = [(item or "").strip() for item in table["adduct"].to_pylist()]
            if name == "train":
                for label in labels:
                    if label and label not in adducts:
                        adducts[label] = len(adducts) + 1
            metadata["adduct"][offset:end] = [adducts.get(label, 0) for label in labels]
            if name == "test":
                test_records.append(encode(table.to_pylist()))
            offset = end
        if offset != len(indices):
            raise ValueError(f"Read {offset} of {len(indices)} {name} rows")
        np.save(output / f"{name}_metadata.npy", metadata, allow_pickle=False)
        if name == "test":
            np.save(output / "test.npy", np.concatenate(test_records), allow_pickle=False)
        print(f"Prepared {name}: {offset:,} spectra, {(metadata['precursor'] > 0).sum():,} measured precursors", flush=True)
    write_json(manifest, {"inputs": settings, "adducts": adducts, "split": plan})
    return adducts


class Split:
    def __init__(self, output, name, limit=None):
        path = output / "test.npy" if name == "test" else LOCAL_MIST / "data" / f"{name}.npy"
        self.records = np.load(path, mmap_mode="r", allow_pickle=False)[:limit]
        self.metadata = np.load(output / f"{name}_metadata.npy", mmap_mode="r", allow_pickle=False)[:limit]
        if len(self.records) != len(self.metadata):
            raise ValueError(f"Misaligned peaks and metadata in {name}")

    def __len__(self):
        return len(self.records)

    def batch(self, selection, device, measured=True):
        rows = self.records[selection]
        inputs = feature_batch(rows, device)
        if measured:
            meta = self.metadata[selection]
            inputs += (torch.as_tensor(meta["precursor"].copy(), device=device),
                       torch.as_tensor(meta["adduct"].astype(np.int64), device=device))
        targets = torch.as_tensor(np.unpackbits(rows["target"], axis=1, count=FP_BITS), device=device)
        return inputs, targets


def evaluate(model, data, device, batch_size, arm, adducts, threshold=None):
    probabilities, targets = collect_predictions(
        model, data, batch_size, device,
        lambda split, selection, where: split.batch(selection, where, measured=arm != "recursive_mist"),
        autocast=arm != "dreams",
    )
    names = np.asarray(["(unknown)", *adducts])
    report = fingerprint_report(probabilities, targets, names[data.metadata["adduct"]], threshold=threshold)
    return report, np.packbits(probabilities >= report["threshold"], axis=1)


def training(args):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    cache = args.output.parent if args.smoke else args.output
    adducts = json.loads((cache / "data.json").read_text())["adducts"]
    validation = Split(cache, "validation", 16 if args.smoke else None)
    test = Split(cache, "test", 2 if args.smoke else None)
    out = args.output / args.arm
    out.mkdir(exist_ok=True)
    if args.arm == "dreams":
        model = DreamsFingerprint(args.dreams, device).to(device)
        trained = model.head
        optimizer = torch.optim.AdamW(trained.parameters(), lr=3e-4, fused=True)
    else:
        payload = torch.load(args.mist, map_location="cpu", weights_only=True, mmap=True)
        if payload["architecture"] != NATIVE_ARCHITECTURE:
            raise ValueError("Expected a spectrum-only Recursive MIST checkpoint")
        if args.arm == "recursive_mist":
            model = NativeSpectrumMist(payload["backbone_config"], payload["residual_width"])
            model.load_state_dict(payload["model"])
            model.to(device)
            del payload
            threshold, _ = evaluate(model, validation, device, args.batch_size, args.arm, adducts)
            save_test(out, model, test, device, args, adducts, threshold)
            return
        model = trained = PeakMist(payload, len(adducts)).to(device)
        del payload
        optimizer = optimizer_for(trained, device)
    data = Split(cache, "train", 1024 if args.smoke else None)
    batch_size = args.batch_size
    microbatch = args.microbatch
    stream = BatchStream(len(data), batch_size, seed=SEED)
    budget = args.hours * 3600
    config = dict(arm=args.arm, seed=SEED, budget_seconds=budget, batch_size=batch_size,
                  microbatch=microbatch, smoke=args.smoke, loss="soft_tanimoto",
                  checkpoint=identity(args.dreams if args.arm == "dreams" else args.mist))
    best_path, resume = out / "selected.pt", out / "resume.pt"
    elapsed = step = 0
    best = None
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if saved["config"] != config:
            raise ValueError("Resume settings differ")
        trained.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        elapsed, step, best = saved["elapsed"], saved["step"], saved["best"]
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved

    def status(stage, **extra):
        info = {**config, "stage": stage, "pid": os.getpid(), "updates": step, "training_seconds": elapsed,
                "spectra_seen": step * batch_size, "best_validation": best, **extra}
        write_json(out / "status.json", info)
        print(f"{args.arm} {stage} | {step:,} updates | {elapsed:.1f} training seconds | {extra}", flush=True)

    status("training")
    next_save = elapsed + 900
    def finished():
        return step >= 3 if args.smoke else elapsed >= budget

    while not finished():
        started = monotonic()
        trained.train()
        optimizer.zero_grad(set_to_none=True)
        parts = np.split(stream.indices(step), batch_size // microbatch)
        losses = torch.zeros((), device=device)
        for indices in parts:
            inputs, target = data.batch(indices, device)
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if args.arm == "mist" else nullcontext()
            with amp:
                probabilities, _ = model(inputs)
            loss = soft_tanimoto_distance(probabilities.float(), target.float()).mean() / len(parts)
            loss.backward()
            losses += loss.detach()
        torch.nn.utils.clip_grad_norm_(trained.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        value = float(losses)
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite soft Tanimoto loss")
        elapsed += monotonic() - started
        step += 1
        if step == 1:
            status("first_update", loss=value, peak_cuda_gib=torch.cuda.max_memory_reserved() / 2**30)
        if finished() or elapsed >= next_save:
            report, _ = evaluate(model, validation, device, microbatch, args.arm, adducts)
            if best is None or report["tanimoto"] > best["tanimoto"]:
                best = report
                atomic_save({"config": config, "model": trained.state_dict(), "validation": best}, best_path)
            atomic_save({"config": config, "model": trained.state_dict(), "optimizer": optimizer.state_dict(),
                         "elapsed": elapsed, "step": step, "best": best, "cpu_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state(device)}, resume)
            status("checkpoint", loss=value, validation_tanimoto=report["tanimoto"])
            next_save = elapsed + 900
    selected = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
    trained.load_state_dict(selected["model"])
    save_test(out, model, test, device, args, adducts, selected["validation"])
    status("complete")


def save_test(output, model, test, device, args, adducts, validation):
    report, packed = evaluate(model, test, device, args.microbatch, args.arm, adducts, validation["threshold"])
    source_rows = np.load(SPLITS / "test_rows.npy", allow_pickle=False)[:len(test)]
    np.savez_compressed(output / "fingerprints.npz", source_rows=source_rows, packed=packed)
    write_json(output / "fingerprint_metrics.json", {"validation": validation, "holdout": report})
    print(f"{args.arm} holdout Tanimoto {report['tanimoto']:.6f} ({len(test):,} molecules)", flush=True)


def supervise(args):
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    stages = ("mist", "dreams", "recursive_mist", "decoder")
    for stage in stages:
        write_json(args.output / "queue.json", {"stage": stage, "pid": os.getpid(), "order": stages,
                                                 "hours_per_training_arm": args.hours, "smoke": args.smoke})
        batch, micro = (64, 16) if stage == "mist" else (64, 32)
        command = [sys.executable, "-X", "utf8", "-u", "-m", __spec__.name, stage, "--output", str(args.output),
                   "--hours", str(args.hours), "--batch-size", str(batch), "--microbatch", str(micro),
                   "--mist", str(args.mist), "--dreams", str(args.dreams)]
        if args.smoke:
            command.append("--smoke")
        with (args.output / f"{stage}.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if result.returncode:
            write_json(args.output / "queue.json", {"stage": "failed", "failed_stage": stage,
                                                     "exit_code": result.returncode})
            raise SystemExit(result.returncode)
    write_json(args.output / "queue.json", {"stage": "complete", "order": stages, "smoke": args.smoke})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("prepare", "mist", "dreams", "recursive_mist", "decoder", "queue"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mist", type=Path, default=LOCAL_MIST / "selected.ckpt")
    parser.add_argument("--dreams", type=Path, default=ARTIFACTS / "dreams_embedding.pt")
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if min(args.hours, args.batch_size, args.microbatch) <= 0 or args.batch_size % args.microbatch:
        parser.error("Use a positive training budget and a microbatch that divides the batch size")
    args.output.mkdir(parents=True, exist_ok=True)
    init_worker()
    if args.arm == "prepare":
        prepare(args.output)
    elif args.arm == "queue":
        with run_lock(args.output / "queue.lock"):
            supervise(args)
    elif args.arm == "decoder":
        from .casmi_encoder_decoder import compare
        compare(args.output, args.smoke)
    else:
        training(args)


if __name__ == "__main__":
    main()

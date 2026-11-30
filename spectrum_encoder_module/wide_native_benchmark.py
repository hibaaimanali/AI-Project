"""Benchmark full native MIST training steps and keep every compiler cache local."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .finetune_data import SEED, write_json
from .native_mist import NativeSpectrumEncoder
from .native_mist_training import EMA_DECAY, PairedTrainingData
from .wide_native_lock import run_lock
from .wide_native_model import choose_forward, optimizer_for, rank_ledger, step, widen


def workspace_compile_environment(output):
    root = output.resolve() / "compiler_cache"
    destinations = {"TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_HOME": "triton_home",
                    "TRITON_CACHE_DIR": "triton", "TRITON_DUMP_DIR": "triton_dump", "TRITON_OVERRIDE_DIR": "triton_override",
                    "CUDA_CACHE_PATH": "cuda", "XDG_CACHE_HOME": "xdg", "TMP": "tmp", "TEMP": "tmp", "TMPDIR": "tmp"}
    for name, suffix in destinations.items():
        path = root / suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"


def initialized(args, data, batch_size, mode, device):
    torch.manual_seed(SEED)
    generator = np.random.default_rng(SEED + 7)
    paired = max(2, batch_size // 8)
    model, _ = widen(args.teacher, device)
    weight_ledger = rank_ledger(model)
    primary_indices = generator.choice(len(data.training), size=(args.steps + 3, batch_size - paired), replace=False)
    teaching_indices = generator.choice(len(data.paired_rows), size=(args.steps + 3, paired), replace=False)
    reference = torch.load(args.teacher, map_location="cpu", weights_only=True, mmap=True)
    prior = NativeSpectrumEncoder(reference, device)
    inputs = data.batch(primary_indices[0], teaching_indices[0], device)[0]
    model.eval()
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        before = prior.model(inputs)[0]
        widened = model(inputs)[0]
        widening_error = float((before - widened).abs().max())
    torch.set_float32_matmul_precision(precision)
    del prior, reference
    if widening_error > 2e-5:
        raise RuntimeError(f"Function-preserving widening failed: max abs delta {widening_error}")
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        eager = model(inputs)[0].float()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY))
    forward = choose_forward(model, mode)
    began = monotonic()
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        measured = forward(inputs)[0].float()
    parity = (eager - measured).abs()
    compile_and_eval = monotonic() - began
    numeric = {"max_abs": float(parity.max()), "mean_abs": float(parity.mean()),
               "locked_fingerprint_agreement": float(((eager >= 0.2) == (measured >= 0.2)).float().mean())}
    model.train()
    optimizer = optimizer_for(model, device)
    torch.cuda.reset_peak_memory_stats()

    def interval(lo, hi):
        torch.cuda.synchronize()
        began = monotonic()
        for index in range(lo, hi):
            batch = data.batch(primary_indices[index], teaching_indices[index], device)
            value = step(model, forward, optimizer, batch, 1.0, device)
            ema.update_parameters(model)
        torch.cuda.synchronize()
        return monotonic() - began, float(value)

    warmup, warmup_loss = interval(0, 3)
    duration, final_loss = interval(3, args.steps + 3)
    reserved = torch.cuda.max_memory_reserved(device)
    capacity = torch.cuda.get_device_properties(device).total_memory
    return {"mode": mode, "batch_size": batch_size, "paired_per_batch": paired, "measured_steps": args.steps,
            "spectra_per_second": batch_size * args.steps / duration, "seconds": duration,
            "compile_and_eval_seconds": compile_and_eval, "warmup_and_backward_seconds": warmup,
            "final_loss": final_loss, "warmup_loss": warmup_loss, "widening_max_absolute_fp32_delta": widening_error,
            "compiled_prediction_parity": numeric, "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "peak_reserved_gib": reserved / 1024**3, "total_device_gib": capacity / 1024**3,
            "adequate_headroom": reserved <= capacity * 0.78, "rank_ledger": weight_ledger}


def worker(args):
    workspace_compile_environment(args.output)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    data = PairedTrainingData(args.raw_cache, args.pairs, warm=True)
    run_sizes = args.batch_sizes if args.worker == "eager" else args.batch_sizes[:1]
    results = []
    for size in run_sizes:
        try:
            result = initialized(args, data, size, args.worker, device)
        except torch.cuda.OutOfMemoryError as error:
            result = {"mode": args.worker, "batch_size": size, "memory_error": str(error)}
        results.append(result)
        write_json(args.output / f"benchmark_{args.worker}.json", {"results": results})
        print(args.worker, size, result.get("spectra_per_second", result.get("memory_error")), flush=True)
        torch.cuda.empty_cache()


def benchmark(args):
    workspace_compile_environment(args.output)
    report = {"status": "running", "attempts": [], "objective": "BF16 packed native MIST, AdamW and EMA"}
    dest = args.output / "benchmark.json"
    write_json(dest, report)

    def run_mode(mode, sizes, cap):
        command = [sys.executable, "-X", "utf8", "-u", "-m", "spectrum_encoder_module.wide_native_benchmark",
                   "--output", str(args.output), "--raw-cache", str(args.raw_cache), "--pairs", str(args.pairs),
                   "--teacher", str(args.teacher), "--steps", str(args.steps), "--worker", mode,
                   "--batch-sizes", *(str(size) for size in sizes)]
        log = args.output / f"benchmark_{mode}.log"
        attempt = {"mode": mode, "hard_cap_seconds": cap, "log": str(log)}
        started = monotonic()
        try:
            with log.open("a", encoding="utf-8") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=cap, check=False)
            attempt["status"] = "complete" if result.returncode == 0 else "worker_failed"
            attempt["return_code"] = result.returncode
        except subprocess.TimeoutExpired:
            attempt["status"] = "time_limit"
        path = args.output / f"benchmark_{mode}.json"
        attempt["seconds"] = monotonic() - started
        if attempt["status"] == "complete" and path.exists():
            attempt["results"] = json.loads(path.read_text(encoding="utf-8"))["results"]
        report["attempts"].append(attempt)
        write_json(dest, report)
        return attempt.get("results", [])

    eager_results = run_mode("eager", args.batch_sizes, 180)
    usable = [result for result in eager_results if result.get("adequate_headroom")]
    if not usable:
        raise RuntimeError("No eager batch size passed the GPU headroom test")
    eager = max(usable, key=lambda result: result["spectra_per_second"])
    fastest = eager
    for mode, cap in (("residual_tail", 150), ("full", 210)):
        results = run_mode(mode, [eager["batch_size"]], cap)
        for result in results:
            numeric = result.get("compiled_prediction_parity", {})
            if (result.get("adequate_headroom") and numeric.get("mean_abs", 1) <= 0.003
                    and numeric.get("locked_fingerprint_agreement", 0) >= 0.997
                    and (result["spectra_per_second"] >= fastest["spectra_per_second"]
                         or (fastest["mode"] == "eager" and result["spectra_per_second"] >= eager["spectra_per_second"] * 0.97))):
                fastest = result
    report.update(status="complete", selected=fastest, fastest_eager=eager)
    write_json(dest, report)
    print(f"Selected {fastest['mode']} at batch {fastest['batch_size']} | {fastest['spectra_per_second']:.1f} spectra/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-cache", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--worker")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=(48, 64, 96, 128))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
    else:
        with run_lock(args.output / "benchmark.lock"):
            benchmark(args)


if __name__ == "__main__":
    main()

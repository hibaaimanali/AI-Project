"""Measure serial eager and compiled raw-encoder training with a hard time cap."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from .encoder_training import _step, expand_inputs
from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import SEED, write_json
from .mist_pilot import WEIGHT_DECAY


def _worker(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    run = expand_inputs(args, device)
    model = run.model
    forward = model if args.worker == "eager" else torch.compile(model, backend=args.worker, dynamic=True)
    validation = run.validation[:256]
    probabilities, targets = collect_predictions(forward, validation, args.batch_size, device, run.batch_fn)
    np.savez(args.scratch / f"{args.worker}_predictions.npz", probability=probabilities, targets=targets)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=WEIGHT_DECAY, fused=True)
    rng = np.random.default_rng(SEED)
    batches = rng.choice(len(run.train), size=(args.steps * 3 + 2, args.batch_size), replace=False)

    def block(start, stop):
        torch.cuda.synchronize(device)
        began = monotonic()
        for index in range(start, stop):
            loss = _step(run, optimizer, batches[index], device, forward)
        torch.cuda.synchronize(device)
        return monotonic() - began, loss.item()

    warmup, first_loss = block(0, 2)
    measurements = [block(2 + i * args.steps, 2 + (i + 1) * args.steps) for i in range(3)]
    duration = [seconds for seconds, _ in measurements]
    report = {"backend": args.worker, "first_two_steps_seconds": warmup, "first_loss": first_loss,
              "timed_block_seconds": duration, "last_batch_losses": [loss for _, loss in measurements],
              "median_spectra_per_second": args.batch_size * args.steps / median(duration),
              "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3}
    write_json(args.scratch / f"{args.worker}.json", report)


def benchmark(args):
    if args.backend == "eager" or args.steps < 1 or args.batch_size < 1 or args.max_seconds < 1:
        raise ValueError("Expected a compiled backend, positive batch size and steps, and a positive hard cap")
    began = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output.resolve() / "compile_cache"
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1",
                   "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"), "TRITON_CACHE_DIR": str(cache / "triton")}
    report = {"batch_size": args.batch_size, "steps_per_block": args.steps, "max_seconds": args.max_seconds,
              "recommended_backend": "eager", "status": "running", "modes": {}}
    report_path = args.output / "expanded_benchmark.json"
    write_json(report_path, report)
    with TemporaryDirectory(prefix="benchmark_", dir=args.output) as scratch_file:
        scratch = Path(scratch_file)
        for mode in ("eager", args.backend):
            prefix = [sys.executable, "-X", "utf8", "-m", "spectrum_encoder_module.benchmark_expanded"]
            command = [*prefix, "--output", str(args.output), "--batch-size", str(args.batch_size),
                       "--steps", str(args.steps), "--worker", mode, "--scratch", str(scratch)]
            if args.raw_cache:
                command.extend(("--raw-cache", str(args.raw_cache)))
            print(f"Benchmarking {mode} | {max(0, args.max_seconds - (monotonic() - began)):.0f} seconds remain", flush=True)
            try:
                subprocess.run(command, env=environment, check=True,
                               timeout=max(0.01, args.max_seconds - (monotonic() - began)))
            except subprocess.TimeoutExpired:
                report.update(status="time_cap_reached", stopped_mode=mode)
                break
            except subprocess.CalledProcessError as error:
                report.update(status="worker_failed", stopped_mode=mode, returncode=error.returncode)
                break
            report["modes"][mode] = json.loads((scratch / f"{mode}.json").read_text(encoding="utf-8"))
            write_json(report_path, report)
        else:
            with np.load(scratch / "eager_predictions.npz") as eager, np.load(scratch / f"{args.backend}_predictions.npz") as compiled:
                targets = eager["targets"]
                if not np.array_equal(targets, compiled["targets"]):
                    raise RuntimeError("Benchmark validation contains different reference targets")
                groups = np.repeat("validation", len(targets))
                reference = fingerprint_report(eager["probability"], targets, groups)
                candidate = fingerprint_report(compiled["probability"], targets, groups, threshold=reference["threshold"])
                delta = candidate["tanimoto"] - reference["tanimoto"]
                report["validation_parity"] = {"readings": len(targets), "threshold": reference["threshold"],
                                               "eager_tanimoto": reference["tanimoto"],
                                               "compiled_tanimoto": candidate["tanimoto"], "compiled_minus_eager": delta,
                                               "max_abs_probability_delta": float(np.max(np.abs(eager["probability"] - compiled["probability"])))}
            modes = report["modes"]
            speedup = modes[args.backend]["median_spectra_per_second"] / modes["eager"]["median_spectra_per_second"]
            if speedup >= 1.05 and abs(delta) <= 0.002:
                report["recommended_backend"] = args.backend
            report.update(status="measured", compiled_speedup=speedup)
    report["seconds"] = monotonic() - began
    write_json(report_path, report)
    print(f"Benchmark {report['status']} | recommended backend {report['recommended_backend']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument("--backend", default="inductor")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--steps", default=12, type=int)
    parser.add_argument("--max-seconds", default=240, type=float)
    parser.add_argument("--worker")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.worker:
        _worker(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()

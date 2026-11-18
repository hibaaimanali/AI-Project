"""Compare warmed eager and compiled MIST training on the same cache batches."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .finetune_data import DTYPE, SEED, write_json
from .finetune_mist import optimizer_for, train_step
from .mist_encoder import MistEncoder


def benchmark(cache, checkpoint, backend, batch_size, timed_steps, memory_fraction, report):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    device = torch.device("cuda")
    indices = np.random.default_rng(SEED).choice(
        len(cache), size=(timed_steps, batch_size), replace=False,
    )
    result = {"backend": backend, "batch_size": batch_size, "steps_per_block": timed_steps,
              "gpu": torch.cuda.get_device_name(), "concurrent_timed_training": True}

    def block(model, optimizer, batches):
        torch.cuda.synchronize()
        started = perf_counter()
        for batch in batches:
            loss = train_step(model, optimizer, cache, batch, device)
        torch.cuda.synchronize()
        return perf_counter() - started, float(loss)

    model = MistEncoder(checkpoint, device).model.train()
    optimizer = optimizer_for(model)
    eager_warmup, _ = block(model, optimizer, indices[:2])
    eager_before, _ = block(model, optimizer, indices)
    result["eager_warmup_seconds"] = eager_warmup
    result["eager_blocks_seconds"] = [eager_before]
    write_json(report, {**result, "state": "compiling"})
    print(f"Eager block {eager_before:.3f} s. Compiling {backend}.", flush=True)
    compile_start = perf_counter()
    try:
        compiled = torch.compile(model, backend=backend, dynamic=False)
        first, _ = block(compiled, optimizer, indices[:1])
        compiled_seconds = []
        for _ in range(3):
            duration, loss = block(compiled, optimizer, indices)
            if not np.isfinite(loss):
                raise RuntimeError("Nonfinite compiled training loss")
            compiled_seconds.append(duration)
            eager_after, _ = block(model, optimizer, indices)
            result["eager_blocks_seconds"].append(eager_after)
        result.update({
            "state": "measured", "compile_and_first_step_seconds": first,
            "compiled_blocks_seconds": compiled_seconds,
            "eager_to_compiled_speedup": median(result["eager_blocks_seconds"]) / median(compiled_seconds),
        })
    except (RuntimeError, OSError, AssertionError, ImportError) as error:
        result.update({"state": "failed", "seconds_before_error": perf_counter() - compile_start,
                       "error_type": type(error).__name__, "error": str(error)})
        write_json(report, result)
        raise
    write_json(report, result)
    print(f"Measured eager/compiled speedup {result['eager_to_compiled_speedup']:.2f}x", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("mist_msg_noaug.ckpt"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--timed-steps", type=int, default=20)
    parser.add_argument("--memory-fraction", type=float, default=0.38)
    parser.add_argument("--backend", default="inductor")
    args = parser.parse_args()
    cache = np.memmap(args.cache, dtype=DTYPE, mode="r")
    benchmark(cache, args.checkpoint, args.backend, args.batch_size, args.timed_steps,
              args.memory_fraction, args.report)


if __name__ == "__main__":
    main()

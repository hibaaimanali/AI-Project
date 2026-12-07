"""Run GNPS alignment, student fine-tuning, and held-out evaluation in order."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic

import torch

from .finetune_data import write_json
from .peak_group_data import ROOT, SEED, TEST_SIZE, prepare
from .peak_group_decoder import evaluate, train as train_decoder
from .peak_group_mist import train as train_mist
from .wide_native_lock import run_lock


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    start = monotonic()
    test_size = 24 if args.smoke else args.test_size
    evaluation_hours = 1.0 if test_size >= 1000 else 0.75

    def status(stage, **details):
        record = dict(stage=stage, smoke=args.smoke, started_at=started_at, pid=os.getpid(),
                      target_hours=args.hours if not args.smoke else None, test_spectra=test_size,
                      elapsed_seconds=round(monotonic() - start, 1), **details)
        write_json(args.output / "status.json", record)
        print(record, flush=True)

    started_at = datetime.now(timezone.utc).isoformat()
    stage = "retrieval"
    try:
        status(stage)
        manifest = args.output / "retrieval.json"
        if not manifest.exists():
            prepare(args.library, args.output, args.smoke, args.train_size, args.test_size)
        elif json.loads(manifest.read_text())["splits"]["test"]["spectra"] != test_size:
            raise ValueError("Cached retrieval has a different held-out sample size. Use a new output directory.")
        stage = "mist"
        # Reserve the tail of the wall-clock budget for downstream stages.
        mist_seconds = max(60, (args.hours - 3 - evaluation_hours) * 3600 - (monotonic() - start))
        status(stage, stage_budget_seconds=0 if args.smoke else round(mist_seconds))
        train_mist(args.output, mist_seconds, args.smoke)
        torch.cuda.empty_cache()
        stage = "decoder"
        decoder_seconds = max(60, (args.hours - evaluation_hours) * 3600 - (monotonic() - start))
        status(stage, stage_budget_seconds=0 if args.smoke else round(decoder_seconds))
        train_decoder(args.output, decoder_seconds, args.smoke)
        torch.cuda.empty_cache()
        stage = "evaluation"
        status(stage)
        evaluate(args.output, args.smoke)
        status("complete")
    except Exception as error:
        status("failed", failed_stage=stage, error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=ROOT / "gnps-library.json")
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--train-size", type=int, default=50000)
    parser.add_argument("--test-size", type=int, default=TEST_SIZE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.hours < 4 and not args.smoke:
        parser.error("Use at least four hours, or --smoke for a short run.")
    with run_lock(args.output / "experiment.lock"):
        run(args)

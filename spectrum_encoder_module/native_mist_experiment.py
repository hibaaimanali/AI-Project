"""Supervise the matched native-MIST run and finalize it within the experiment window."""

import argparse
import ctypes
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from .mist_experiment import run_stage, set_stage


def _alive(pid):
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258
    finally:
        kernel.CloseHandle(handle)


def run(args):
    training_deadline = datetime.fromisoformat(args.training_deadline)
    deadline = datetime.fromisoformat(args.deadline)
    if training_deadline.tzinfo is None or deadline.tzinfo is None or training_deadline >= deadline:
        raise ValueError("Training and final deadlines require offsets and time for evaluation")
    output = args.output
    report = output / "native_training_report.json"
    trainer = int((output / "native_training.pid").read_text().strip())
    set_stage(output, "matched_training", trainer_pid=trainer, training_deadline=args.training_deadline,
              final_deadline=args.deadline)
    while _alive(trainer):
        if datetime.now(deadline.tzinfo) >= deadline:
            raise RuntimeError("Matched trainer is still active at the final boundary")
        sleep(20)
    if not report.exists():
        run_stage(output, "native_training_recovery", "spectrum_encoder_module.native_mist_training", [
            "train", "--raw-cache", args.raw_cache, "--output", output, "--deadline", args.training_deadline,
        ])
    baseline_status = output / "binned_baseline" / "status.json"
    while datetime.now(deadline.tzinfo).timestamp() < training_deadline.timestamp() + 100:
        if baseline_status.exists() and json.loads(baseline_status.read_text(encoding="utf-8"))["stage"] == "training_complete":
            break
        sleep(10)
    log = output / "native_evaluation.log"
    command = [sys.executable, "-X", "utf8", "-u", "-m", "spectrum_encoder_module.native_mist_evaluate",
               "--data", str(args.data), "--unlabeled-data", str(args.unlabeled_data), "--prior", str(args.prior),
               "--raw-cache", str(args.raw_cache), "--output", str(output)]
    for attempt in (1, 2):
        remaining = (deadline - datetime.now(deadline.tzinfo)).total_seconds()
        if remaining <= 0:
            raise RuntimeError("Final experiment boundary was reached before evaluation completed")
        set_stage(output, "final_evaluation", attempt=attempt, log=str(log))
        with log.open("a", encoding="utf-8") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False, timeout=remaining)
        if result.returncode == 0:
            summary = json.loads((output / "native_result.json").read_text(encoding="utf-8"))
            set_stage(output, "complete", result=summary)
            return
    raise RuntimeError(f"The final evaluator failed twice. See {log}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--unlabeled-data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-deadline", required=True)
    parser.add_argument("--deadline", required=True)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        set_stage(args.output, "failed", error=str(error))
        raise


if __name__ == "__main__":
    main()

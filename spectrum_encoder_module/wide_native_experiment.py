"""Supervise benchmark, restartable training, and frozen evaluation of widened MIST."""

import argparse
import json
from pathlib import Path
from time import sleep

from .finetune_data import write_json
from .mist_experiment import run_stage, set_stage
from .wide_native_lock import RunInUse, legacy_owner, run_lock


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _benchmark_ready(path):
    return path.exists() and _read(path)["status"] == "complete"


def _ensure_benchmark(output, reference):
    manifest = output / "benchmark.json"
    waiting = False
    while not _benchmark_ready(manifest):
        owner = legacy_owner(output / "benchmark.pid")
        if owner is None:
            try:
                with run_lock(output / "benchmark.lock"):
                    pass
            except RunInUse:
                pass
            else:
                if not _benchmark_ready(manifest):
                    run_stage(output, "benchmark_supervised", "spectrum_encoder_module.wide_native_benchmark", reference)
                return
        if not waiting:
            set_stage(output, "waiting_for_benchmark")
            waiting = True
        sleep(10)


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    reference = ["--output", out, "--raw-cache", args.raw_cache, "--pairs", args.pairs, "--teacher", args.teacher]
    benchmark_path = out / "benchmark.json"
    _ensure_benchmark(out, reference)
    if not (out / "resume_smoke.json").exists():
        run_stage(out, "resume_smoke", "spectrum_encoder_module.wide_native_resume_smoke", ["--output", out])
    if not (out / "training_report.json").exists():
        train_args = [*reference, "--hours", args.hours]
        training_log = out / "train.log"
        log_start = training_log.stat().st_size if training_log.exists() else 0
        try:
            run_stage(out, "train", "spectrum_encoder_module.wide_native_train", train_args)
        except RuntimeError:
            with training_log.open("rb") as stream:
                stream.seek(log_start)
                log = stream.read().decode("utf-8", errors="replace")
            evidence = ("BackendCompilerFailed", "InductorError", "torch._dynamo.exc.Unsupported")
            if _read(benchmark_path)["selected"]["mode"] == "eager" or not any(item in log for item in evidence):
                raise
            write_json(out / "use_eager_recovery.json", {"reason": "Inductor runtime failure during durable training", "log": str(out / "train.log")})
            run_stage(out, "train_eager_recovery", "spectrum_encoder_module.wide_native_train", train_args)
    if not (out / "result.json").exists():
        run_stage(out, "evaluate", "spectrum_encoder_module.wide_native_evaluate", [
            *reference, "--data", args.data, "--unlabeled-data", args.unlabeled_data, "--prior", args.prior,
        ])
    set_stage(out, "complete", result=_read(out / "result.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "raw-cache", "pairs", "teacher", "data", "unlabeled-data", "prior"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=10.0)
    args = parser.parse_args()
    try:
        with run_lock(args.output / "supervisor.lock"):
            legacy = legacy_owner(args.output / "experiment.pid")
            if legacy is not None:
                raise RunInUse(f"The existing experiment launcher (PID {legacy[0]}) is still running")
            for name in ("training.lock", "evaluation.lock"):
                with run_lock(args.output / name):
                    pass
            try:
                run(args)
            except Exception as error:
                set_stage(args.output, "failed", error=str(error))
                raise
    except RunInUse as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

"""Run the GPU phases for a verified codebook student through an absolute deadline."""

import argparse
from datetime import datetime
import os
from pathlib import Path

from .mist_experiment import read_json, run_stage, set_stage


def verify_student(args):
    import torch

    from .distill_expand import cached_mist, mist_adducts
    from .encoder_validation import collect_predictions, fingerprint_report
    from .finetune_data import write_json
    from .finetune_mist import tensor_batch
    from .mist_encoder import MistEncoder

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    report = read_json(args.output / "distill_report.json")
    checkpoint = args.output / "student.ckpt"
    device = torch.device("cuda")
    encoder = MistEncoder(checkpoint, device).materialize_for_inference()
    cache = cached_mist(args.prior, "validation")
    probability, targets = collect_predictions(encoder.model, cache, args.batch_size, device, tensor_batch)
    threshold = report["selected"]["validation"]["threshold"]
    result = fingerprint_report(probability, targets, mist_adducts(cache), threshold=threshold)
    margin = report["teacher_validation_tanimoto"] - result["tanimoto"]
    result.update(teacher_minus_student_tanimoto=margin, within_teacher_margin=margin <= 0.01,
                  threshold_source="CPU student validation", parameters=encoder.parameter_count,
                  checkpoint=str(checkpoint.resolve()))
    write_json(args.output / "student_gpu_validation.json", result)
    print(f"Student CUDA validation | mean Tanimoto {result['tanimoto']:.6f} | teacher gap {margin:.6f}", flush=True)
    if not result["within_teacher_margin"]:
        raise RuntimeError("Codebook checkpoint failed the same-threshold CUDA student validation margin")


def run(args):
    output = args.output
    report = read_json(output / "distill_report.json")
    if not report["within_teacher_margin"] or report["selected"]["optimizer_step"] <= 0:
        raise RuntimeError("Expansion requires a trained codebook student within the 0.01 teacher margin")
    cutoff = datetime.fromisoformat(args.deadline)
    if cutoff.tzinfo is None:
        raise ValueError("The deadline must include its UTC offset")
    module = "spectrum_encoder_module.codebook_experiment"
    if not (output / "student_gpu_validation.json").exists():
        run_stage(output, "student_gpu_validation", module,
                  ["--prior", args.prior, "--output", output, "--batch-size", args.batch_size, "--verify-only"])
    validation = read_json(output / "student_gpu_validation.json")
    if not validation["within_teacher_margin"]:
        raise RuntimeError("Codebook student is outside the CUDA-validation teacher margin")

    benchmark = output / "expanded_benchmark.json"
    training = output / "expand_report.json"
    if not training.exists():
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        compile_cache = output.resolve() / "compile_cache"
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(compile_cache / "inductor")
        os.environ["TRITON_CACHE_DIR"] = str(compile_cache / "triton")
        if not benchmark.exists() or read_json(benchmark)["status"] == "running":
            run_stage(output, "benchmark", "spectrum_encoder_module.benchmark_expanded", [
                "--output", output, "--raw-cache", args.raw_cache, "--batch-size", args.batch_size,
                "--max-seconds", args.benchmark_seconds,
            ])
        backend = read_json(benchmark)["recommended_backend"]
        remaining = (cutoff - datetime.now(cutoff.tzinfo)).total_seconds()
        if remaining <= 0:
            raise RuntimeError("The training deadline passed before expansion started")
        resume_status = output / "expand_status.json"
        elapsed = read_json(resume_status)["training_seconds"] if resume_status.exists() else 0
        common = ["--data", args.data, "--prior", args.prior, "--output", output, "--raw-cache", args.raw_cache,
                  "--batch-size", args.batch_size]
        training_args = [*common, "--hours", (remaining + elapsed) / 3600, "--deadline", args.deadline]
        print(f"Expansion backend {backend} | training cutoff {cutoff.isoformat()}", flush=True)
        try:
            run_stage(output, "expand", "spectrum_encoder_module.distill_expand",
                      ["expand", *training_args, "--compile-backend", backend])
        except RuntimeError:
            if backend == "eager":
                raise
            print("Compiled expansion failed. Resuming with eager execution.", flush=True)
            run_stage(output, "expand_eager_recovery", "spectrum_encoder_module.distill_expand", ["expand", *training_args])

    if not (output / "test_report.json").exists():
        run_stage(output, "test", "spectrum_encoder_module.distill_expand", [
            "test", "--data", args.data, "--prior", args.prior, "--output", output, "--raw-cache", args.raw_cache,
        ])
    predictions = output / "competition_fingerprints.npz"
    if not predictions.exists():
        manifest = output / "final_checkpoint.json"
        checkpoint = read_json(manifest)["checkpoint"] if manifest.exists() else output / "expanded.ckpt"
        run_stage(output, "unlabeled_inference", "spectrum_encoder_module.raw_inference", [
            "--data", args.unlabeled_data, "--checkpoint", checkpoint, "--output", predictions,
        ])
    set_stage(output, "complete", holdout_report=str(output / "test_report.json"), unlabeled_fingerprints=str(predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--unlabeled-data", type=Path)
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument("--deadline")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--benchmark-seconds", type=int, default=240)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_student(args)
        return
    if not all((args.data, args.unlabeled_data, args.raw_cache, args.deadline)):
        parser.error("data, unlabeled data, raw cache, and deadline are required for the full run")
    try:
        run(args)
    except Exception as error:
        set_stage(args.output, "failed", error=str(error))
        raise


if __name__ == "__main__":
    main()

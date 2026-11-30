"""Distill a compact, full-depth MIST student with trainable weight sharing."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mist.metrics import cosine_distance, fingerprint_loss

from .distill_expand import cached_mist, mist_adducts
from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import SEED, write_json
from .finetune_mist import atomic_save, formula_only_batch, spectrum_response, tensor_batch
from .mist_encoder import MistEncoder
from .mist_pilot import CLIP_NORM, LOSS_WEIGHTS
from .shared_linear import SharedLinear, materialize_shared_linears


CENTERS = 256
LEARNING_RATE = 1e-5
DISTILLATION_WEIGHT = 0.9
CODEBOOK_MODULES = (
    *(f"encoder.peak_attn_layers.{i}.linear2" for i in range(4)),
    *(f"encoder.peak_attn_layers.{i}.linear1" for i in range(1, 4)),
    "decoder.predict_bricks.3.0", "decoder.gate_bricks.1.0",
)
SECOND_CODEBOOK_MODULES = ("encoder.peak_attn_layers.0.linear1", "encoder.pairwise_featurizer.layers.0",
                           "decoder.predict_bricks.2.0", "decoder.gate_bricks.2.0", "decoder.gate_bricks.3.0")


def _measure(model, validation, names, batch_size):
    device = torch.device("cpu")
    probability, target = collect_predictions(model, validation, batch_size, device, tensor_batch)
    report = fingerprint_report(probability, target, names)
    report["spectrum_response"] = spectrum_response(validation, probability)
    blank, _ = collect_predictions(model, validation, batch_size, device, formula_only_batch)
    report["without_fragments"] = fingerprint_report(blank, target, names, threshold=report["threshold"])
    report["fragment_ablation_tanimoto_delta"] = report["tanimoto"] - report["without_fragments"]["tanimoto"]
    return report


def _train_step(student, teacher, optimizer, cache, indices):
    batch, target = tensor_batch(cache, indices, torch.device("cpu"))
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        soft, teacher_aux = teacher(batch)
    prediction, student_aux = student(batch)
    supervised, _ = fingerprint_loss(prediction, target, student_aux["intermediate_predictions"], **LOSS_WEIGHTS)
    distillation = cosine_distance(prediction, soft).mean()
    distillation += 0.1 * sum(cosine_distance(first, second).mean() for first, second in zip(
        student_aux["intermediate_predictions"], teacher_aux["intermediate_predictions"], strict=True))
    loss = DISTILLATION_WEIGHT * distillation + (1 - DISTILLATION_WEIGHT) * supervised
    loss.backward()
    torch.nn.utils.clip_grad_norm_((p for p in student.parameters() if p.requires_grad), CLIP_NORM,
                                  error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def run(args):
    began = monotonic()
    deadline = began + 60 * args.minutes
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    if args.teacher_checkpoint:
        teacher_path = args.teacher_checkpoint
        measured = json.loads((teacher_path.parent / "student_gpu_validation.json").read_text(encoding="utf-8"))
        selected = {"checkpoint": str(teacher_path.resolve()), "parameters": measured["parameters"], "validation": measured}
        comparison = {"selected": "prior_codebook_student", "models": {"prior_codebook_student": selected}}
        modules = SECOND_CODEBOOK_MODULES
        artifact = args.output
    else:
        comparison = json.loads((args.output / "teacher_comparison.json").read_text(encoding="utf-8"))
        selected = comparison["models"][comparison["selected"]]
        teacher_path = Path(selected["checkpoint"])
        modules = CODEBOOK_MODULES
        artifact = args.output / "fallback_codebook"
    payload = torch.load(teacher_path, map_location="cpu", weights_only=True, mmap=True)
    teacher_encoder = MistEncoder(teacher_path, "cpu", payload=payload)
    student = deepcopy(teacher_encoder.model)
    teacher = teacher_encoder.materialize_for_inference().model
    for name in modules:
        layer = student.get_submodule(name)
        packed = SharedLinear.from_linear(layer, CENTERS)
        relative_error = (layer.weight - packed.dense_weight()).norm() / layer.weight.norm()
        print(f"Packed {name} | relative weight RMSE {relative_error.item():.5f}", flush=True)
        student.set_submodule(name, packed, strict=True)
    artifact.mkdir(parents=True, exist_ok=True)
    write_json(artifact / "teacher_comparison.json", comparison)
    config = {**payload["config"]["model"]}
    config["shared_linears"] = {**config.get("shared_linears", {}), **dict.fromkeys(modules, CENTERS)}
    checkpoint = artifact / "student.ckpt"
    validation = cached_mist(args.prior, "validation")
    train = cached_mist(args.prior, "train")
    names = mist_adducts(validation)
    teacher_metric = selected["validation"]["tanimoto"]
    parameters = sum(value.numel() for value in student.parameters())
    if args.max_parameters is not None and parameters > args.max_parameters:
        raise RuntimeError(f"Packed model has {parameters:,} stored learned scalars; cap {args.max_parameters:,}")
    trainable = [layer.codebook for layer in student.modules() if isinstance(layer, SharedLinear)]
    codebook_parameters = sum(value.numel() for value in trainable)
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0)
    report = {"architecture": "mist_codebook_student", "teacher_checkpoint": str(teacher_path.resolve()),
              "teacher_validation_tanimoto": teacher_metric, "parameters": parameters,
              "teacher_parameters": selected["parameters"], "parameter_reduction": 1 - parameters / selected["parameters"],
              "codebook_parameters_updated": codebook_parameters, "teacher_bytes": teacher_path.stat().st_size,
              "codebook_centers_per_row": CENTERS, "codebook_modules": list(config["shared_linears"]),
              "new_codebook_modules": list(modules),
              "distillation_weight": DISTILLATION_WEIGHT, "teacher_cpu_validation": _measure(teacher, validation, names, args.eval_batch_size),
              "candidates": []}
    rng = np.random.default_rng(SEED + 272)
    order = rng.choice(len(train), size=args.steps * args.batch_size, replace=False)
    progress_path = artifact / "codebook_progress.json"
    best = None

    def validate(step):
        nonlocal best
        started = monotonic()
        dense = materialize_shared_linears(deepcopy(student).eval())
        result = _measure(dense, validation, names, args.eval_batch_size)
        value = float(result["tanimoto"])
        del dense
        candidate = {"optimizer_step": step, "spectrum_exposures": step * args.batch_size, "validation": result}
        report["candidates"].append(candidate)
        if step > 0 and (best is None or value > best["validation"]["tanimoto"]):
            best = candidate
            atomic_save({"architecture": report["architecture"], "config": {"model": config},
                         "ema_model": student.state_dict(), "selection": best,
                         "teacher": report["teacher_checkpoint"], "teacher_parameters": selected["parameters"],
                         "parameter_reduction": report["parameter_reduction"]}, checkpoint)
        report["training_seconds"] = monotonic() - began
        report["validation_seconds"] = monotonic() - started
        write_json(progress_path, report)
        print(f"Codebook student | step {step:,} | validation Tanimoto {value:.6f} | "
              f"blank-fragment delta {result['fragment_ablation_tanimoto_delta']:+.5f}", flush=True)

    validate(0)
    steps = 0
    recent = []
    for start in range(0, len(order), args.batch_size):
        if monotonic() >= deadline:
            break
        # The teacher has no dropout. Keep the student's forward deterministic while updating centroids.
        loss = _train_step(student, teacher, optimizer, train, order[start:start + args.batch_size])
        recent.append(loss)
        steps += 1
        if steps % 10 == 0:
            print(f"Codebook distill | step {steps:,} | loss {np.mean(recent):.6f}", flush=True)
            recent.clear()
        if steps % args.validate_every == 0:
            validate(steps)
    if steps and report["candidates"][-1]["optimizer_step"] != steps:
        validate(steps)
    if best is None:
        raise RuntimeError("No codebook-distilled checkpoint was produced within the CPU budget")
    packed = MistEncoder(checkpoint, "cpu")
    batch, _ = tensor_batch(validation, slice(0, 4), torch.device("cpu"))
    with torch.inference_mode():
        values, _ = packed.model(batch)
        expanded = packed.materialize_for_inference().model(batch)[0]
    if not torch.equal(values, expanded):
        raise RuntimeError("Materialized codebook weights changed predictions")
    byte_count = checkpoint.stat().st_size
    margin = teacher_metric - best["validation"]["tanimoto"]
    report.update(stage="checkpoint_ready", checkpoint=str(checkpoint.resolve()), selected=best,
                  optimizer_steps=steps, spectrum_exposures=steps * args.batch_size,
                  training_seconds=monotonic() - began, teacher_minus_student_tanimoto=margin,
                  within_teacher_margin=margin <= 0.01, maximum_teacher_margin=0.01,
                  checkpoint_bytes=byte_count, checkpoint_byte_reduction=1 - byte_count / report["teacher_bytes"],
                  materialized_parameter_count=sum(p.numel() for p in packed.model.parameters()),
                  materialization_parity=True)
    write_json(artifact / "distill_report.json", report)
    write_json(progress_path, report)
    print(f"Selected trained codebook checkpoint | {parameters:,} scalar parameters | "
          f"{report['checkpoint_byte_reduction']:.2%} smaller checkpoint | Tanimoto {best['validation']['tanimoto']:.6f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--validate-every", type=int, default=20)
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--max-parameters", type=int)
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.eval_batch_size, args.steps, args.validate_every, args.minutes) <= 0:
        parser.error("CPU distillation dimensions and budget must be positive")
    run(args)


if __name__ == "__main__":
    main()

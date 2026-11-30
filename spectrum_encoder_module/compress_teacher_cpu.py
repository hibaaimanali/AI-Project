"""Fit a four-block MIST student against teacher activations on CPU."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from .distill_expand import cached_mist, mist_adducts
from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import SEED, write_json
from .finetune_mist import atomic_save, tensor_batch
from .mist_encoder import MistEncoder


FF_WIDTH = 1216


class Deadline(Exception):
    """Stop after retaining the best completed calibration candidate."""


@torch.inference_mode()
def activations(model, cache, indices, size, layers, deadline, *, capture_outputs=True):
    device = torch.device("cpu")
    inputs = {i: [] for i in layers}
    outputs = {i: [] for i in layers}
    handles = []

    def input_hook(layer_index):
        def hook(module, args):
            inputs[layer_index].append(args[0][positions, batch_positions].float())
        return hook

    def output_hook(layer_index):
        def hook(module, args, result):
            outputs[layer_index].append(result[positions, batch_positions].float())
        return hook

    for layer_index in layers:
        layer = model.encoder.peak_attn_layers[layer_index]
        handles.append(layer.linear1.register_forward_pre_hook(input_hook(layer_index)))
        if capture_outputs:
            handles.append(layer.linear2.register_forward_hook(output_hook(layer_index)))
    rng = torch.Generator().manual_seed(SEED)
    try:
        for start in range(0, len(indices), size):
            if monotonic() >= deadline:
                raise Deadline
            batch, _ = tensor_batch(cache, indices[start:start + size], device)
            counts = batch["num_peaks"]
            fragment_count = counts - 1
            random_fragment = (torch.rand(len(counts), generator=rng) * fragment_count).long()
            positions = torch.stack((counts - 1, torch.zeros_like(counts), random_fragment)).flatten()
            batch_positions = torch.arange(len(counts)).repeat(3)
            model.encoder(batch)
    finally:
        for handle in handles:
            handle.remove()
    return ({i: torch.cat(values) for i, values in inputs.items()},
            {i: torch.cat(values) for i, values in outputs.items() if values})


@torch.no_grad()
def fit_block(block, original, inputs, expected):
    original_hidden = original.linear1(inputs).relu_()
    salience = original_hidden.std(dim=0) * original.linear2.weight.norm(dim=0)
    order = salience.topk(FF_WIDTH).indices.sort().values
    hidden = original_hidden[:, order]
    center, output_center = hidden.mean(dim=0), expected.mean(dim=0)
    hidden -= center
    normal = hidden.T @ hidden
    ridge = normal.diagonal().mean() * 0.002
    normal.diagonal().add_(ridge)
    weight = torch.linalg.solve(normal, hidden.T @ (expected - output_center))
    bias = output_center - center @ weight
    block.linear1 = nn.Linear(inputs.shape[1], FF_WIDTH)
    block.linear2 = nn.Linear(FF_WIDTH, inputs.shape[1])
    block.linear1.weight.copy_(original.linear1.weight[order])
    block.linear1.bias.copy_(original.linear1.bias[order])
    block.linear2.weight.copy_(weight.T)
    block.linear2.bias.copy_(bias)
    fitted = hidden @ weight + output_center
    return float((fitted - expected).square().mean() / (expected - output_center).square().mean().clamp_min(1e-9))


@torch.inference_mode()
def cls_embedding(model, cache, indices, batch_size, deadline):
    encoded = []
    for start in range(0, len(indices), batch_size):
        if monotonic() >= deadline:
            raise Deadline
        batch, _ = tensor_batch(cache, indices[start:start + batch_size], torch.device("cpu"))
        encoded.append(model.encoder(batch))
    return torch.cat(encoded)


@torch.no_grad()
def _fold_alignment(decoder, baseline, transform, shift):
    current = (decoder.initial_predict, *decoder.gate_bricks)
    previous = (baseline.initial_predict, *baseline.gate_bricks)
    for (projection, _), (original, _) in zip(current, previous, strict=True):
        projection.weight.copy_(original.weight @ transform.T)
        projection.bias.copy_(original.bias + original.weight @ shift)


def align_cls(args):
    began = monotonic()
    deadline = began + 60 * args.minutes
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    artifact = args.output / "fallback_cpu"
    candidate_source = artifact / "student.ckpt"
    result_path = artifact / "compression_report.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    base_candidate = result["best"]
    teacher = MistEncoder(Path(result["teacher_checkpoint"]), "cpu").model
    payload = torch.load(candidate_source, map_location="cpu", weights_only=True, mmap=True)
    student = MistEncoder(candidate_source, "cpu", payload=payload).model
    baseline = deepcopy(student.decoder)
    cache = cached_mist(args.prior, "train")
    validation = cached_mist(args.prior, "validation")
    names = mist_adducts(validation)
    size = args.batch_size
    chosen = np.random.default_rng(SEED + 143).choice(len(cache), size=args.rows, replace=False)
    result["alignment_train_readings"] = len(chosen)
    try:
        teacher_hidden = cls_embedding(teacher, cache, chosen, size, deadline)
        student_hidden = cls_embedding(student, cache, chosen, size, deadline)
        print(f"Captured {len(chosen):,} paired precursor embeddings for decoder alignment.", flush=True)
        drift = teacher_hidden - student_hidden
        center, drift_mean = student_hidden.mean(dim=0), drift.mean(dim=0)
        inputs = (student_hidden - center).double()
        residual = (drift - drift_mean).double()
        normal, target = inputs.T @ inputs, inputs.T @ residual
        mean_variance = normal.diagonal().mean()
        identity = torch.eye(normal.shape[0], dtype=normal.dtype)
        device = torch.device("cpu")
        for alpha in (0.005, 0.025, 0.1):
            if monotonic() >= deadline:
                raise Deadline
            delta = torch.linalg.solve(normal + alpha * mean_variance * identity, target).float()
            _fold_alignment(student.decoder, baseline, torch.eye(delta.shape[0]) + delta, drift_mean - center @ delta)
            probabilities, targets = collect_predictions(student, validation, size, device, tensor_batch)
            score = fingerprint_report(probabilities, targets, names)
            candidate = f"{base_candidate}_cls_ridge_{alpha:g}"
            result["candidate_metrics"][candidate] = score
            if score["tanimoto"] > result["candidate_metrics"][result["best"]]["tanimoto"]:
                result["best"] = candidate
                result["teacher_minus_student_tanimoto"] = result["teacher_cuda_tanimoto"] - score["tanimoto"]
                payload.update(ema_model=student.state_dict(), selection={"validation": score}, initialization=candidate)
                atomic_save(payload, artifact / "student_aligned.ckpt")
            result["alignment_elapsed_seconds"] = monotonic() - began
            write_json(result_path, result)
            print(f"{candidate} | validation Tanimoto {score['tanimoto']:.6f} | "
                  f"{result['alignment_elapsed_seconds'] / 60:.1f} min", flush=True)
        result["alignment_status"] = "completed"
    except Deadline:
        result["alignment_status"] = "time_budget"
    write_json(result_path, result)


def run(args):
    began = monotonic()
    deadline = began + 60 * args.minutes
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    source = json.loads((args.output / "teacher_comparison.json").read_text(encoding="utf-8"))
    selected = source["models"][source["selected"]]
    teacher_checkpoint = Path(selected["checkpoint"])
    loaded = torch.load(teacher_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    device = torch.device("cpu")
    teacher = MistEncoder(teacher_checkpoint, device, payload=loaded).model
    config = {**loaded["config"]["model"], "feedforward_size": FF_WIDTH}
    student = deepcopy(teacher)
    calibration = cached_mist(args.prior, "train")
    validation = cached_mist(args.prior, "validation")
    names = mist_adducts(validation)
    indices = np.random.default_rng(SEED + 111).choice(len(calibration), size=args.rows, replace=False)
    layers = range(config["peak_attn_layers"])
    artifact = args.output / "fallback_cpu"
    artifact.mkdir(parents=True, exist_ok=True)
    report_path = artifact / "compression_report.json"
    checkpoint = artifact / "student.ckpt"
    result = {"rows_for_regression": len(indices), "validation_readings": len(validation),
              "teacher_checkpoint": str(teacher_checkpoint.resolve()),
              "teacher_cuda_tanimoto": selected["validation"]["tanimoto"], "candidate_metrics": {}, "best": None}
    write_json(report_path, result)

    def evaluate(name, model, reconstruction=None):
        probability, target = collect_predictions(model, validation, args.batch_size, device, tensor_batch)
        validation_report = fingerprint_report(probability, target, names)
        result["candidate_metrics"][name] = validation_report
        if name != "teacher_cpu" and (result["best"] is None or validation_report["tanimoto"] >
                                       result["candidate_metrics"][result["best"]]["tanimoto"]):
            result["best"] = name
            parameter_count = sum(p.numel() for p in model.parameters())
            result.update(student_parameters=parameter_count,
                          parameter_reduction=1 - parameter_count / selected["parameters"],
                          teacher_minus_student_tanimoto=result["teacher_cuda_tanimoto"] - validation_report["tanimoto"])
            atomic_save({"architecture": "mist_student", "config": {"model": config}, "ema_model": model.state_dict(),
                         "teacher": str(teacher_checkpoint.resolve()), "teacher_parameters": selected["parameters"],
                         "parameter_reduction": result["parameter_reduction"], "retained_teacher_layers": list(layers),
                         "selection": {"validation": validation_report}, "initialization": name}, checkpoint)
        if reconstruction is not None:
            result.setdefault("relative_residual_errors", {})[name] = reconstruction
        result["elapsed_seconds"] = monotonic() - began
        write_json(report_path, result)
        print(f"{name} | validation Tanimoto {validation_report['tanimoto']:.6f} | "
              f"{result['elapsed_seconds'] / 60:.1f} min", flush=True)

    try:
        teacher_inputs, teacher_outputs = activations(teacher, calibration, indices, args.batch_size, layers, deadline)
        print(f"Captured teacher activations for {len(indices):,} training readings.", flush=True)
        independent = []
        for stage in layers:
            original = teacher.encoder.peak_attn_layers[stage]
            block = student.encoder.peak_attn_layers[stage]
            independent.append(fit_block(block, original, teacher_inputs[stage], teacher_outputs[stage]))
        evaluate("independent_ridge", student, independent)
        evaluate("teacher_cpu", teacher)
        sequential = []
        for stage in layers:
            original = teacher.encoder.peak_attn_layers[stage]
            block = student.encoder.peak_attn_layers[stage]
            if stage == 0:
                sequential.append(independent[stage])
                continue
            inputs, _ = activations(student, calibration, indices, args.batch_size, (stage,), deadline,
                                    capture_outputs=False)
            expected = teacher_inputs[stage] + teacher_outputs[stage] - inputs[stage]
            sequential.append(fit_block(block, original, inputs[stage], expected))
            print(f"Matched residuals for block {stage + 1} | relative MSE {sequential[-1]:.5f}", flush=True)
        evaluate("sequential_ridge", student, sequential)
        result["status"] = "completed"
    except Deadline:
        result["status"] = "time_budget"
    result["elapsed_seconds"] = monotonic() - began
    write_json(report_path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=23)
    parser.add_argument("--align-cls", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.rows, args.threads, args.minutes) <= 0:
        parser.error("CPU calibration dimensions and budget must be positive")
    (align_cls if args.align_cls else run)(args)


if __name__ == "__main__":
    main()

"""Compare CASMI teachers and run the two timed fingerprint training stages."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mist.utils import chem_utils

from .encoder_validation import collect_predictions, fingerprint_report
from .finetune_data import DTYPE, write_json
from .finetune_mist import tensor_batch
from .mist_encoder import ADDUCT_ALIASES, MistEncoder, NEGATIVE_ADDUCT, NEGATIVE_ADDUCT_INDEX


def cached_mist(prior, split):
    return np.memmap(prior / f"{split}.bin", mode="r", dtype=DTYPE)


def mist_adducts(records):
    aliases = {canonical: display for display, canonical in ADDUCT_ALIASES.items()}
    names = {index: aliases.get(name, name) for name, index in chem_utils.ion_to_idx.items()}
    names[NEGATIVE_ADDUCT_INDEX] = NEGATIVE_ADDUCT
    return np.asarray([names[int(index)] for index in records["ion"]])


def compare(args, device):
    records = cached_mist(args.prior, "validation")
    adducts = mist_adducts(records)
    paths = {"released_aug": args.aug, "casmi_finetuned": args.finetuned}
    if args.noaug is not None:
        paths["released_noaug"] = args.noaug
    reports = {}
    for name, path in paths.items():
        encoder = MistEncoder(path, device)
        probabilities, targets = collect_predictions(encoder.model, records, args.eval_batch_size, device, tensor_batch)
        report = fingerprint_report(probabilities, targets, adducts)
        original_adducts = adducts != NEGATIVE_ADDUCT
        positive_report = fingerprint_report(probabilities[original_adducts], targets[original_adducts],
                                             adducts[original_adducts], threshold=report["threshold"])
        reports[name] = {"checkpoint": str(path.resolve()), "parameters": encoder.parameter_count,
                         "validation": report, "original_adducts": positive_report}
        print(f"Teacher {name} | {encoder.parameter_count:,} parameters | "
              f"Tanimoto {report['tanimoto']:.5f} | threshold {report['threshold']:g}", flush=True)
        del encoder
    selected = max(reports, key=lambda name: reports[name]["validation"]["tanimoto"])
    write_json(args.output / "teacher_comparison.json", {
        "selected": selected, "models": reports, "validation_cache": str((args.prior / "validation.bin").resolve()),
        "selection_metric": "mean Tanimoto on identical molecule-disjoint usable validation readings",
        "negative_adduct": "Released checkpoints use an untrained zero-initialized input column for [M-H]-.",
    })
    print(f"Selected teacher {selected}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("compare", "distill", "expand", "test"))
    artifact = Path(__file__).parent / "artifacts"
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=artifact / "mist_casmi_9h")
    parser.add_argument("--output", type=Path, default=artifact / "mist_distill_expand")
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument("--noaug", type=Path)
    parser.add_argument("--aug", type=Path, default=artifact / "mist_msg_aug.ckpt")
    parser.add_argument("--finetuned", type=Path, default=artifact / "mist_casmi_9h" / "mist_finetuned.ckpt")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--hours", type=float)
    parser.add_argument("--deadline", help="Absolute training cutoff as a timezone-aware ISO 8601 timestamp")
    parser.add_argument("--stop-at-margin", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-backend", default="eager")
    parser.add_argument("--plateau-patience", type=int, default=4)
    parser.add_argument("--plateau-min-delta", type=float, default=0.001)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if args.phase == "compare":
        compare(args, device)
    else:
        from .encoder_training import run_phase
        run_phase(args, device)


if __name__ == "__main__":
    main()

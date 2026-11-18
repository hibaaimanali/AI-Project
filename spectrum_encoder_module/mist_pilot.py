"""Measure a single fine-tuning pass over 1,000 CASMI spectra on CUDA."""

import argparse
from collections import Counter, defaultdict
from itertools import batched
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
from mist.metrics import fingerprint_loss

from SMILES_decoder_module.fingerprint import MORGAN, achiral_molecule
from .data import ARTIFACTS, FORMULA_COLUMN, PEAK_COLUMNS, fingerprint_array, parquet_rows
from .mist_encoder import MistEncoder, mist_batch, spectrum_to_mist


SPECTRA = 1000
SEED = 42
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-6
CLIP_NORM = 5.0
LOSS_WEIGHTS = {"cosine_weight": 1.0, "tanimoto_weight": 0.1, "iterative_weight": 0.4}
COLUMNS = (*PEAK_COLUMNS, FORMULA_COLUMN, "adduct", "precursor_mz", "instrument_type",
           "normalized_smiles", "inchikey14")


def sample_spectra(data, rng):
    # A buffer lets unsupported spectra be replaced while retaining a seeded random order.
    with pq.ParquetFile(data) as source:
        boundaries = np.cumsum([0, *(source.metadata.row_group(i).num_rows
                                     for i in range(source.num_row_groups))])
    indices = rng.choice(boundaries[-1], size=2 * SPECTRA, replace=False)
    positions = defaultdict(set)
    sampled_order = {}
    groups = np.searchsorted(boundaries, indices, side="right") - 1
    for order, (index, group) in enumerate(zip(indices, groups, strict=True)):
        position = (int(group), int(index - boundaries[group]))
        sampled_order[position] = order
        positions[position[0]].add(position[1])
    return sorted(parquet_rows(data, COLUMNS, positions=positions),
                  key=lambda item: sampled_order[item[0]])


def preprocess(rows):
    examples = []
    skipped = Counter()
    keys = set()
    for _, row in rows:
        feature, reason = spectrum_to_mist(row)
        if reason:
            skipped[reason] += 1
            continue
        try:
            mol = achiral_molecule(row["normalized_smiles"] or "")
        except ValueError:
            skipped["invalid_reference_smiles"] += 1
            continue
        target = fingerprint_array(MORGAN.GetFingerprint(mol))
        examples.append((feature, target))
        keys.add(row["inchikey14"])
        if len(examples) == SPECTRA:
            return examples, dict(skipped), len(keys)
    raise RuntimeError(f"Only {len(examples)} usable pilot spectra out of {len(rows)}: {skipped}")


def run(data, checkpoint, output, batch_size):
    began = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The MIST pilot requires CUDA with native BF16 support")

    read_start = perf_counter()
    rows = sample_spectra(data, np.random.default_rng(SEED))
    read_time = perf_counter() - read_start
    print(f"Loaded {len(rows):,} randomly sampled spectra in {read_time:.2f} s.", flush=True)
    prep_start = perf_counter()
    examples, skipped, compounds = preprocess(rows)
    prep_time = perf_counter() - prep_start
    print(f"Prepared {len(examples):,} inputs in {prep_time:.2f} s. Skips: {skipped}", flush=True)

    model_start = perf_counter()
    encoder = MistEncoder(checkpoint, device)
    model = encoder.model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY, fused=True)
    torch.cuda.synchronize()
    setup_time = perf_counter() - model_start
    torch.cuda.reset_peak_memory_stats()
    print(f"Fine-tuning {encoder.parameter_count:,} parameters on {torch.cuda.get_device_name()}.",
          flush=True)

    train_start = perf_counter()
    losses = []
    sizes = []
    for step, examples_batch in enumerate(batched(examples, batch_size), start=1):
        features, labels = zip(*examples_batch, strict=True)
        batch = mist_batch(features, device)
        targets = torch.as_tensor(np.stack(labels), dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted, auxiliary = model(batch)
        loss, _ = fingerprint_loss(
            predicted.float(), targets,
            [prediction.float() for prediction in auxiliary["intermediate_predictions"]],
            **LOSS_WEIGHTS,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())
        sizes.append(len(examples_batch))
        if step == 1 or step % 10 == 0:
            print(f"Step {step} | {sum(sizes):,}/{SPECTRA:,} spectra | loss {loss.item():.4f}", flush=True)
    torch.cuda.synchronize()
    train_time = perf_counter() - train_start
    batch_losses = torch.stack(losses).cpu().numpy()

    report = {
        "source": str(data.resolve()), "initial_checkpoint": str(checkpoint.resolve()),
        "spectra_used": len(examples), "compounds": compounds,
        "spectra_screened": len(examples) + sum(skipped.values()), "skip_counts": skipped,
        "optimizer_steps": len(sizes), "trainable_parameters": encoder.parameter_count,
        "settings": {
            "seed": SEED, "batch_size": batch_size, "optimizer": "fused AdamW",
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "gradient_clip_norm": CLIP_NORM, "loss_weights": LOSS_WEIGHTS,
            "precision": "BF16 autocast / FP32 weights and loss",
        },
        "timings_seconds": {
            "parquet_read": read_time, "preprocessing": prep_time, "model_setup": setup_time,
            "training_pass": train_time, "pilot_total": perf_counter() - began,
        },
        "training_spectra_per_second": len(examples) / train_time,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "mean_training_loss": float(np.average(batch_losses, weights=sizes)),
        "first_batch_loss": float(batch_losses[0]), "last_batch_loss": float(batch_losses[-1]),
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("mist_msg_noaug.ckpt"))
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "mist_pilot.json")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= SPECTRA:
        parser.error(f"--batch-size must be between 1 and {SPECTRA}")
    run(args.data, args.checkpoint, args.output, args.batch_size)


if __name__ == "__main__":
    main()

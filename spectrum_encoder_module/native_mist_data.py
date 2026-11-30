"""Prepare paired, training-only MIST inputs and teacher targets for spectral distillation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from .finetune_data import COLUMNS, DTYPE, SEED, _prepare_chunk, _project_rows, init_worker, write_json
from .finetune_mist import tensor_batch
from .mist_encoder import MistEncoder
from .raw_spectra import open_cache


def identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def _build_chunk(task):
    rows, positions = task
    records, _, _, used = _prepare_chunk(rows, include_positions=True)
    return records, positions[used]


def _tasks(data, source_rows, raw_positions):
    offset = 0
    for table in _project_rows(data, source_rows, COLUMNS):
        for batch in table.to_batches(max_chunksize=1024):
            stop = offset + len(batch)
            yield batch.to_pylist(), raw_positions[offset:stop]
            offset = stop
    if offset != len(source_rows):
        raise RuntimeError("Paired teacher inputs did not align with source rows")


def prepare_mist(data, raw_cache, output, rows=98_304, workers=4):
    raw, cache = open_cache(raw_cache, "train")
    if cache["source"] != identity(data):
        raise RuntimeError("Paired MIST inputs must use the same source as the isolated training cache")
    manifest = output / "paired_inputs.json"
    features = output / "paired_mist.bin"
    indices = output / "paired_raw_indices.npy"
    settings = {"source": identity(data), "raw_train": identity(raw_cache / "raw_train.bin"), "sample_rows": rows}
    if manifest.exists():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        if report["settings"] != settings or features.stat().st_size != report["accepted"] * DTYPE.itemsize:
            raise RuntimeError("Paired teacher input cache has different data or settings")
        return report
    selected = np.sort(np.random.default_rng(SEED + 313).choice(len(raw), min(rows, len(raw)), replace=False))
    source_rows = np.asarray(raw["source_row"][selected], dtype=np.int64)
    temporary = features.with_suffix(".bin.tmp")
    retained = []
    with temporary.open("wb") as stream, ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for count, (records, positions) in enumerate(pool.map(_build_chunk, _tasks(data, source_rows, selected),
                                                              buffersize=workers * 2), start=1):
            records.tofile(stream)
            retained.append(positions)
            if count % 64 == 0:
                print(f"Paired teacher features | {sum(len(chunk) for chunk in retained):,} accepted", flush=True)
    accepted = np.concatenate(retained)
    if not len(accepted):
        raise RuntimeError("No training-only spectra accepted by MIST")
    temporary.replace(features)
    with indices.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, accepted, allow_pickle=False)
    indices.with_suffix(".tmp").replace(indices)
    report = {"settings": settings, "accepted": len(accepted), "sampled": len(selected)}
    write_json(manifest, report)
    print(f"Paired teacher inputs ready | {len(accepted):,}/{len(selected):,} accepted", flush=True)
    return report


@torch.inference_mode()
def prepare_targets(output, checkpoint, device, batch_size=64):
    features = output / "paired_mist.bin"
    manifest = output / "paired_targets.json"
    settings = {"paired_inputs": identity(features), "teacher": identity(checkpoint)}
    if manifest.exists():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        if report["settings"] != settings:
            raise RuntimeError("Paired teacher targets were generated from different data or weights")
        return report
    records = np.memmap(features, mode="r", dtype=DTYPE)
    encoder = MistEncoder(checkpoint, device).materialize_for_inference().model
    width = encoder.encoder.hidden_size
    paths = [output / "paired_probabilities.npy", output / "paired_summaries.npy"]
    temporary = [path.with_suffix(".tmp") for path in paths]
    targets = [np.lib.format.open_memmap(path, dtype=np.float16, mode="w+", shape=(len(records), size))
               for path, size in zip(temporary, (4096, width), strict=True)]
    for start in range(0, len(records), batch_size):
        stop = min(start + batch_size, len(records))
        batch, _ = tensor_batch(records, slice(start, stop), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            summary = encoder.encoder(batch)
            probability = encoder.decoder(summary)[-1]
        targets[0][start:stop] = probability.float().cpu().numpy()
        targets[1][start:stop] = summary.float().cpu().numpy()
    for array in targets:
        array.flush()
    del array, targets
    for path, cache in zip(paths, temporary, strict=True):
        cache.replace(path)
    report = {"settings": settings, "readings": len(records), "fingerprint_bits": 4096, "summary_width": width,
              "device": str(device), "storage": "FP16"}
    write_json(manifest, report)
    print(f"Frozen teacher targets ready | {len(records):,} paired fingerprints and CLS summaries", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=98_304)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--teacher", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.teacher is not None:
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        prepare_targets(args.output, args.teacher, torch.device("cuda"))
    else:
        prepare_mist(args.data, args.raw_cache, args.output, args.rows, args.workers)


if __name__ == "__main__":
    main()

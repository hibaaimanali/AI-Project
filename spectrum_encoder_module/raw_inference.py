"""Export packed Morgan fingerprints from labeled or unlabeled CASMI readings."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .data import FORMULA_COLUMN, PEAK_COLUMNS
from .expanded_encoder import RawEncoder, load_spectrum_encoder
from .hybrid_encoder import HybridEncoder
from .native_mist import NativeSpectrumEncoder
from .raw_spectra import COLUMNS


def predict(data, checkpoint, output, device, batch_size=64):
    encoder = load_spectrum_encoder(checkpoint, device)
    if not isinstance(encoder, (RawEncoder, HybridEncoder, NativeSpectrumEncoder)):
        raise ValueError("Unlabeled inference requires an expanded raw peak checkpoint")
    positions, formulas, fingerprint_batches = [], [], []
    with pq.ParquetFile(data) as source:
        names = set(source.schema_arrow.names)
        missing = set(PEAK_COLUMNS) - names
        if missing:
            raise ValueError(f"Missing peak columns: {', '.join(sorted(missing))}")
        columns = [name for name in COLUMNS if name in names and name != "normalized_smiles"]
        total = source.metadata.num_rows
        offset = 0
        for batch in source.iter_batches(batch_size=batch_size, columns=columns):
            features, thresholds = [], []
            for index, row in enumerate(batch.to_pylist(), start=offset):
                feature, _ = encoder.featurize(row)
                if feature is None:
                    continue
                positions.append(index)
                formulas.append(row.get(FORMULA_COLUMN) or "")
                features.append(feature)
                thresholds.append(encoder.threshold_for_feature(feature))
            if features:
                bits = encoder.predict(features) >= np.asarray(thresholds)[:, None]
                fingerprint_batches.append(np.packbits(bits, axis=1))
            offset += len(batch)
    fingerprints = np.concatenate(fingerprint_batches) if fingerprint_batches else np.empty((0, 512), dtype=np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, row_index=np.asarray(positions, dtype=np.int64),
                            formula=np.asarray(formulas, dtype=str), fingerprint=fingerprints,
                            input_readings=np.asarray(total), fingerprint_bits=np.asarray(4096),
                            fingerprint_radius=np.asarray(2))
    temporary.replace(output)
    print(f"Predicted {len(positions):,}/{total:,} fingerprints | {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    predict(args.data, args.checkpoint, args.output, torch.device(args.device), args.batch_size)


if __name__ == "__main__":
    main()

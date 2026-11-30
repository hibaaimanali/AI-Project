"""Rebuild the saved MIST splits from Kaggle's mounted competition parquet."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from spectrum_encoder_module.data import PEAK_COLUMNS, clean_peaks
from spectrum_encoder_module.finetune_data import LABEL, _project_rows, _target, init_worker
from spectrum_encoder_module.native_mist import MAX_PEAKS


RECORD = np.dtype([('mz', np.float32, MAX_PEAKS), ('intensity', np.float16, MAX_PEAKS),
                   ('length', np.uint8), ('target', np.uint8, 512)])


def encode(rows):
    result = np.zeros(len(rows), dtype=RECORD)
    for record, row in zip(result, rows, strict=True):
        peaks = clean_peaks(row, MAX_PEAKS)
        if peaks is None:
            raise ValueError('Official train.parquet contains an invalid spectrum at a retained row')
        mz, intensity = peaks
        record['length'] = len(mz)
        record['mz'][:len(mz)] = mz
        record['intensity'][:len(mz)] = np.sqrt(intensity)
        record['target'] = _target(row[LABEL])
    return result


def write_split(source, indices, destination, workers):
    offset = 0
    out = np.lib.format.open_memmap(destination, dtype=RECORD, mode='w+', shape=(len(indices),))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for table in _project_rows(source, indices, [*PEAK_COLUMNS, LABEL]):
            rows = (batch.to_pylist() for batch in table.to_batches(max_chunksize=2048))
            for records in pool.map(encode, rows):
                out[offset:offset + len(records)] = records
                offset += len(records)
    if offset != len(indices):
        raise RuntimeError(f'Cache has {offset} rows, expected {len(indices)}')
    out.flush()
    print(f'MIST_DATA_READY {destination.name} {offset}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--rehearsal', action='store_true')
    args = parser.parse_args()
    split = json.loads(Path('original_split.json').read_text())
    with pq.ParquetFile(args.source) as parquet:
        if args.source.stat().st_size != split['bytes'] or parquet.metadata.num_rows != split['source_rows']:
            raise ValueError('Mounted competition data does not match the original split')
    train = np.flatnonzero(np.unpackbits(np.fromfile('train-membership.bin', dtype=np.uint8), count=split['source_rows']))
    validation = np.load('validation_rows.npy', allow_pickle=False)
    if len(train) != split['train'] or len(validation) != split['validation'] or np.intersect1d(train, validation).size:
        raise ValueError('Original train and validation membership failed verification')
    if args.rehearsal:
        train = np.sort(np.random.default_rng(42).choice(train, 114_688, replace=False))
    write_split(args.source, validation, Path('validation.npy'), 4)
    write_split(args.source, train, Path('train.npy'), 4)


if __name__ == '__main__':
    main()

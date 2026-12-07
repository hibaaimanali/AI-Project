"""Build MS-GPT token and oracle-fingerprint caches from the CASMI holdout split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import safe
from safe._exception import SAFEEncodeError, SAFEFragmentationError

from .fingerprint import FP_BITS, MORGAN, achiral_molecule
from .generate import HERE, _add_upstream_path, supports_formula

MAX_TOKENS = 256


def init_worker():
    global tokenizer, formula_vector
    _add_upstream_path()
    from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec, load_molecule_tokenizer

    tokenizer = load_molecule_tokenizer(str(HERE / ".tokenizer"))
    formula_vector = formula_str_to_vec
    RDLogger.DisableLog("rdApp.*")


def encode_chunk(smiles_batch):
    records = []
    for smiles in smiles_batch:
        try:
            mol = achiral_molecule(smiles)
            formula = CalcMolFormula(mol)
            if not supports_formula(formula):
                continue
        except (ValueError, RuntimeError):
            continue
        canonical = Chem.MolToSmiles(mol)
        try:
            sequence = safe.encode(canonical)
        except (SAFEEncodeError, SAFEFragmentationError):
            sequence = canonical
        if not sequence:
            continue
        body = tokenizer.encode(sequence, add_special_tokens=False)
        if not body or len(body) + 2 > MAX_TOKENS or tokenizer.unk_token_id in body:
            continue
        ids = [tokenizer.bos_token_id, *body, tokenizer.eos_token_id]
        records.append((ids, np.packbits(MORGAN.GetFingerprintAsNumPy(mol)), formula_vector(formula)))
    return records


def build(data, prior, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "train"):
        destination = output / f"{split}.npz"
        manifest = output / f"{split}_data.json"
        if destination.exists() and manifest.exists():
            continue
        columns = ["inchikey14", "normalized_smiles"]
        if split == "train":
            selection = np.load(prior / "train_rows.npy", allow_pickle=False)
            table = pq.read_table(data, columns=columns).take(selection)
        else:
            table = pq.read_table(prior / "validation.parquet", columns=columns)
        molecules = {key: smiles for key, smiles in zip(table[columns[0]].to_pylist(), table[columns[1]].to_pylist(),
                                                        strict=True) if key and smiles}
        smiles = list(molecules.values())
        print(f"{split} | {len(smiles):,} unique connectivity keys from {len(table):,} readings", flush=True)
        ids = np.zeros((len(smiles), MAX_TOKENS), dtype=np.uint16)
        length = np.zeros(len(smiles), dtype=np.uint16)
        fp = np.empty((len(smiles), FP_BITS // 8), dtype=np.uint8)
        formulas = np.empty((len(smiles), 14), dtype=np.float32)
        cursor = 0
        chunks = (smiles[i:i + 256] for i in range(0, len(smiles), 256))
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
            encoded = (rows for group in batched(chunks, workers * 2) for rows in pool.map(encode_chunk, group))
            for index, rows in enumerate(encoded, 1):
                for tokens, packed, formula in rows:
                    ids[cursor, :len(tokens)] = tokens
                    length[cursor], fp[cursor], formulas[cursor] = len(tokens), packed, formula
                    cursor += 1
                if index % 64 == 0:
                    print(f"{split} | {cursor:,} usable molecules encoded", flush=True)
        if not cursor:
            raise RuntimeError(f"No usable SAFE molecules in {split}")
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.savez(file, ids=ids[:cursor], length=length[:cursor], fingerprint=fp[:cursor],
                     formula=formulas[:cursor])
        temporary.replace(destination)
        manifest.write_text(json.dumps({"unique_molecules": len(smiles), "usable_molecules": cursor,
                                        "source_readings": len(table)}, indent=2), encoding="utf-8")
        print(f"{split} | finished with {cursor:,} usable molecules", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    build(args.data, args.prior, args.output, args.workers)

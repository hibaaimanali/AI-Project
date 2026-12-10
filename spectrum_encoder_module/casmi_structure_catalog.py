"""Build and query an offline structure catalog for CASMI retrieval."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from SMILES_decoder_module.fingerprint import MORGAN
from .casmi_formula_priors import csv_stream
from .casmi_scoring import RANK_LIMIT, connectivity_key


CATALOG_FILE = "casmi-structure-catalog.parquet"
CATALOG_DATASET = "casmi-structure-retrieval-catalog"
CATALOG_CUTOFF = 0.40
CATALOG_FORMULAS = 3
SCHEMA = pa.schema([("formula", pa.string()), ("key", pa.string()), ("smiles", pa.string())])
SOURCES = (
    ("coconut_csv_lite-12-2026.zip", "molecular_formula", "standard_inchi_key", "canonical_smiles"),
    ("PubChemLite_exposomics_20260828.csv", "MolecularFormula", "FirstBlock", "SMILES"),
)


def build_catalog(inputs, output, owner):
    output.mkdir(parents=True, exist_ok=True)
    path = output / CATALOG_FILE
    temporary = path.with_suffix(".tmp")
    seen = set()
    with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
        for filename, formula_column, key_column, smiles_column in SOURCES:
            batch = []
            before = len(seen)
            with csv_stream(inputs / filename) as stream:
                for row in csv.DictReader(stream):
                    formula, key, smiles = row[formula_column], row[key_column].partition("-")[0], row[smiles_column]
                    identity = formula, key
                    if not formula or len(key) != 14 or not key.isalpha() or not smiles or "." in smiles or identity in seen:
                        continue
                    seen.add(identity)
                    batch.append(dict(formula=formula, key=key, smiles=smiles))
                    if len(batch) == 65536:
                        writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                        batch.clear()
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            print(f"{filename}: {len(seen) - before:,} unique formula/connectivity entries", flush=True)
    temporary.replace(path)
    metadata = {
        "id": f"{owner}/{CATALOG_DATASET}",
        "title": "CASMI Structure Retrieval Catalog",
        "subtitle": "Offline formula and structure index for CASMI molecular retrieval",
        "description": ("Formula, first-block InChIKey and SMILES extracted from COCONUT December 2026 "
                        "(CC0, https://coconut.naturalproducts.net/download) and PubChemLite for Exposomics "
                        "August 2026 (CC BY 4.0, https://doi.org/10.5281/zenodo.22143400). "
                        "Duplicate formula and connectivity pairs were collapsed."),
        "licenses": [{"name": "CC-BY-4.0"}],
    }
    (output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def catalog_entries(path, formulas):
    entries = defaultdict(dict)
    if not formulas:
        return entries
    wanted = pa.array(sorted(formulas), type=pa.string())
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=65536, columns=SCHEMA.names):
            selected = batch.filter(pc.is_in(batch.column(0), value_set=wanted))
            for formula, key, smiles in zip(*(column.to_pylist() for column in selected.columns), strict=True):
                entries[formula].setdefault(key, smiles)
    return entries


@lru_cache(maxsize=32768)
def candidate_fingerprint(smiles):
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    Chem.RemoveStereochemistry(molecule)
    return np.packbits(MORGAN.GetFingerprintAsNumPy(molecule)), float(rdMolDescriptors.CalcExactMolWt(molecule))


def rank_catalog(entries, fingerprints, neutral_mass):
    scored = []
    for formula, queries in fingerprints.items():
        if not len(queries) or formula not in entries:
            continue
        structures, attributes = [], []
        for raw_key, smiles in entries[formula].items():
            result = candidate_fingerprint(smiles)
            if result is not None and ";" not in smiles:
                structures.append((raw_key, smiles))
                attributes.append(result)
        if not structures:
            continue
        candidates = np.stack([bits for bits, _ in attributes])
        best = np.zeros(len(candidates))
        for query in queries:
            intersection = np.bitwise_count(query & candidates).sum(axis=1)
            union = np.bitwise_count(query | candidates).sum(axis=1)
            np.maximum(best, intersection / union.clip(min=1), out=best)
        for (raw_key, smiles), (_, mass), score in zip(structures, attributes, best, strict=True):
            if score > 0:
                ppm = abs(mass - neutral_mass) / neutral_mass * 1e6 if neutral_mass else 1e6
                scored.append((-float(score), raw_key, smiles, formula, ppm))
    ranked = {}
    for negative_score, _, smiles, formula, ppm in sorted(scored):
        key = connectivity_key(smiles)
        if not key or key in ranked:
            continue
        ranked[key] = dict(key=key, smiles=smiles, formula=formula, mass_error_ppm=ppm,
                           catalog_tanimoto=-negative_score, catalog_rank=len(ranked) + 1)
        if len(ranked) == RANK_LIMIT:
            break
    return list(ranked.values())


def merge_catalog(existing, catalog):
    if not catalog:
        return existing
    prioritized = [row for row in existing if row.get("library_cosine", 0.0) >= 0.70]
    remaining = [row for row in existing if row.get("library_cosine", 0.0) < 0.70]
    previous = {row["key"]: row for row in existing}
    catalog = [{**previous.get(row["key"], {}), **row} for row in catalog]
    merged = {row["key"]: row for row in prioritized}
    for index in range(max(len(catalog), len(remaining))):
        for lane in (catalog, remaining):
            if index < len(lane):
                row = lane[index]
                merged.setdefault(row["key"], row)
                if len(merged) >= RANK_LIMIT:
                    return list(merged.values())[:RANK_LIMIT]
    return list(merged.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    args = parser.parse_args()
    build_catalog(args.inputs, args.output, args.owner)


if __name__ == "__main__":
    main()

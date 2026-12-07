"""Decode paired CASMI holdout fingerprints using identical formula hypotheses."""

from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import torch

from SMILES_decoder_module.fingerprint import FP_BITS
from .casmi_encoder_benchmark import DATA, SPLITS
from .casmi_formula import formula_catalogue, infer_formulas
from .casmi_scoring import connectivity_key
from .casmi_submission import _decode, _rank, _sha
from .data import PEAK_COLUMNS
from .finetune_data import LABEL, _project_rows, write_json
from .full_pipeline import _load_decoder


ARMS = ("mist", "dreams", "recursive_mist")
MEASUREMENTS = ("precursor_mz", "adduct", "ionization_mode", *PEAK_COLUMNS)


def compare(output, smoke):
    torch.set_num_threads(4)
    indices = np.load(SPLITS / "test_rows.npy", allow_pickle=False)[:2 if smoke else None]
    rows = [row for table in _project_rows(DATA, indices, [*MEASUREMENTS, LABEL]) for row in table.to_pylist()]
    if len(rows) != len(indices):
        raise ValueError("Holdout rows do not match the saved split")
    formula_limit = 3
    settings = SimpleNamespace(batch_size=8 if smoke else 4, samples=16, seed=42, workers=4)
    manifest = output / "formula_hypotheses.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["source_rows"] != indices.tolist() or saved["formula_limit"] != formula_limit:
            raise ValueError("Stored decoder hypotheses belong to another holdout")
        hypotheses = saved["hypotheses"]
    else:
        train = np.load(SPLITS / "train_rows.npy", allow_pickle=False)
        catalogue = formula_catalogue(DATA, row_indices=train)
        hypotheses = [infer_formulas([{name: row[name] for name in MEASUREMENTS}], catalogue, formula_limit)
                      for row in rows]
        write_json(manifest, {"source_rows": indices.tolist(), "formula_limit": formula_limit,
                              "hypotheses": hypotheses})
    if not any(item["formula_candidates"] for item in hypotheses):
        raise RuntimeError("The decoder comparison has no formula prompts")
    references = [connectivity_key(row[LABEL]) for row in rows]
    if not all(references):
        raise ValueError("Could not score every holdout reference")
    reports = {}
    decoder = None
    for arm in ARMS:
        path = output / arm / "fingerprints.npz"
        with np.load(path, allow_pickle=False) as file:
            packed = file["packed"]
            if (not np.array_equal(file["source_rows"], indices) or packed.shape != (len(indices), FP_BITS // 8)
                    or packed.dtype != np.uint8):
                raise ValueError(f"Mismatched holdout fingerprints for {arm}")
        database = output / arm / "decoder.sqlite"
        state = json.dumps({"fingerprints": _sha(path), "formulas": _sha(manifest), **vars(settings)}, sort_keys=True)
        with closing(sqlite3.connect(database)) as conn:
            with conn:
                conn.execute("CREATE TABLE IF NOT EXISTS settings (config TEXT NOT NULL)")
                existing = conn.execute("SELECT config FROM settings").fetchone()
                if existing is None:
                    conn.execute("CREATE TABLE IF NOT EXISTS decoder_inputs "
                                 "(id INTEGER PRIMARY KEY, formula TEXT, fingerprint BLOB, candidates TEXT)")
                    conn.execute("CREATE TABLE IF NOT EXISTS prompts "
                                 "(molecule_id INTEGER, input_id INTEGER, PRIMARY KEY(molecule_id, input_id))")
                    prompt = 0
                    for i, (bits, item) in enumerate(zip(packed, hypotheses, strict=True)):
                        for candidate in item["formula_candidates"]:
                            prompt += 1
                            conn.execute("INSERT INTO decoder_inputs VALUES (?, ?, ?, NULL)",
                                         (prompt, candidate["formula"], bits.tobytes()))
                            conn.execute("INSERT INTO prompts VALUES (?, ?)", (i, prompt))
                    conn.execute("INSERT INTO settings VALUES (?)", (state,))
                elif existing[0] != state:
                    raise ValueError(f"Stored decoder inputs changed for {arm}")
            if conn.execute("SELECT 1 FROM decoder_inputs WHERE candidates IS NULL LIMIT 1").fetchone():
                if decoder is None:
                    decoder = _load_decoder({"device": "cuda", "compile_backend": "eager",
                                             "generation": "cached"}, settings.batch_size)
                _decode(conn, settings, decoder)
            ranks = []
            for i, (bits, item, reference) in enumerate(zip(packed, hypotheses, references, strict=True)):
                candidates = _rank(conn, i, bits[None, :], item, (), ())
                ranks.append(next((n for n, candidate in enumerate(candidates, start=1)
                                   if candidate["key"] == reference), None))
            prompts = conn.execute("SELECT COUNT(*) FROM decoder_inputs").fetchone()[0]
        fingerprint = json.loads((output / arm / "fingerprint_metrics.json").read_text())["holdout"]
        report = {"fingerprint": fingerprint, "mrr_at_25": sum(1 / rank for rank in ranks if rank) / len(ranks),
                  "hits_at_25": sum(rank is not None for rank in ranks), "molecules": len(ranks), "prompts": prompts}
        write_json(output / arm / "decoder_metrics.json", report)
        reports[arm] = report
        print(f"{arm} | MRR@25 {report['mrr_at_25']:.6f}", flush=True)
    winner = max(("mist", "dreams"), key=lambda arm: reports[arm]["fingerprint"]["tanimoto"])
    write_json(output / "comparison.json", {"winner_by_holdout_tanimoto": winner, "arms": reports,
                                           "formula_limit": formula_limit, "decoder": vars(settings),
                                           "formula_hypotheses": manifest.name})

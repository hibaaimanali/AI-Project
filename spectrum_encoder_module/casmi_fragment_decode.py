"""Score MS-GPT structures from the selected peak-supervised CASMI checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import torch

from SMILES_decoder_module.generate import supports_formula
from .casmi_formula import format_formula
from .casmi_fragment_mist import ELEMENTS, Spectra, build_model, rank_scores
from .casmi_library_benchmark import ARTIFACTS, CACHE, DATA, measure, metrics
from .casmi_scoring import connectivity_key
from .casmi_submission import _decode, _insert_prompts, _rank, _sha, _state
from .finetune_data import LABEL, _project_rows, write_json
from .full_pipeline import _load_decoder
from .wide_native_lock import run_lock


@torch.inference_mode()
def prepare(run, output, rows, indices, settings):
    manifest = output / "prompts.json"
    fingerprint_path = output / "fingerprints.npy"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["settings"] != settings or saved["source_rows"] != indices.tolist():
            raise ValueError("Cached prompts refer to a different model or holdout")
        fingerprints = np.load(fingerprint_path, allow_pickle=False)
        if fingerprints.shape != (len(rows), 512) or fingerprints.dtype != np.uint8:
            raise ValueError("Cached fingerprints have invalid shape or encoding")
        return saved["hypotheses"], fingerprints

    adducts = json.loads((CACHE / "data.json").read_text())["adducts"]
    data = Spectra(run / "data" / "test", adducts)
    stored = run / "selected_full_test_ranks.npz"
    with np.load(stored, allow_pickle=False) as ranks:
        if not np.array_equal(indices, data.data["source_rows"]) or not np.array_equal(indices, ranks["source_rows"]):
            raise ValueError("Checkpoint scores and test inputs refer to different spectra")
        expected_order = ranks["model"]
    device = torch.device("cuda")
    model, _ = build_model(adducts)
    checkpoint = torch.load(run / "selected.ckpt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    threshold = checkpoint["fingerprint_threshold"]
    del checkpoint
    model.to(device).eval()
    hypotheses, packed = [], []
    for start in range(0, len(rows), 16):
        stop = min(start + 16, len(rows))
        batch = data.batch(np.arange(start, stop), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fingerprint, raw_scores, _, _ = model(batch["inputs"], batch["counts"], batch["features"])
        logits = rank_scores(raw_scores, batch["mask"])
        order = logits.argsort(descending=True, stable=True)[:, :3]
        order = order.masked_fill(~batch["mask"].gather(1, order), -1).cpu().numpy()
        if not np.array_equal(order, expected_order[start:stop]):
            raise ValueError(f"Prediction order changed from the scored checkpoint at row {start}")
        confidence = logits.softmax(dim=1).cpu().numpy()
        packed.append(np.packbits((fingerprint > threshold).cpu().numpy(), axis=1))
        for row, chosen, counts, scores in zip(rows[start:stop], order, data.data["counts"][start:stop], confidence, strict=True):
            candidates = []
            for column in chosen[chosen >= 0]:
                formula = format_formula(dict(zip(ELEMENTS, map(int, counts[column]), strict=True)))
                if not supports_formula(formula):
                    raise ValueError(f"Cannot decode formula {formula}")
                candidates.append({"formula": formula, "score": float(scores[column])})
            hypotheses.append({"neutral_mass": measure(row)[0], "formula_candidates": candidates})
    fingerprints = np.concatenate(packed)
    np.save(fingerprint_path, fingerprints, allow_pickle=False)
    write_json(manifest, {"settings": settings, "source_rows": indices.tolist(), "hypotheses": hypotheses})
    del model
    torch.cuda.empty_cache()
    print(f"Prepared peak-supervised fingerprints and formulas for {len(rows):,} spectra", flush=True)
    return hypotheses, fingerprints


def score(db, output, rows, indices, hypotheses, fingerprints, misses):
    with ProcessPoolExecutor(max_workers=4) as pool:
        references = list(pool.map(connectivity_key, (row[LABEL] for row in rows), chunksize=32))
    if not all(references):
        raise ValueError("Test data contains an unscorable reference structure")
    ranks, missed_ranks = [], []
    with (output / "structure_ranks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_row", "catalogue_miss", "structure_rank", "candidates"])
        for i, (position, item, fingerprint, reference) in enumerate(zip(indices, hypotheses, fingerprints, references, strict=True)):
            candidates = _rank(db, i, fingerprint[None, :], item, (), (), use_cached_competition_keys=True)
            rank = next((n for n, candidate in enumerate(candidates, 1) if candidate["key"] == reference), None)
            ranks.append(rank)
            if position in misses:
                missed_ranks.append(rank)
            writer.writerow([position, position in misses, rank, len(candidates)])
            if (i + 1) % 1000 == 0:
                print(f"Scored {i + 1:,}/{len(rows):,} structures", flush=True)
    return {name: {"spectra": len(values), **metrics(values, (1, 5, 10, 25)),
                   "reciprocal_rank_sum": sum(1 / rank for rank in values if rank is not None)}
            for name, values in (("full", ranks), ("catalogue_misses", missed_ranks))}


def run_decoder(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    run, output = args.run, args.output
    indices = np.load(run / "data" / "test" / "source_rows.npy", allow_pickle=False)
    misses = set(np.load(run / "data" / "catalogue_misses.npy", allow_pickle=False))
    if len(indices) != 5000 or len(misses) != 716 or not misses <= set(indices):
        raise ValueError("Expected the full 5,000-spectrum holdout and 716 catalogue misses")
    columns = [LABEL, "precursor_mz", "adduct", "ionization_mode"]
    rows = [row for batch in _project_rows(DATA, indices, columns) for row in batch.to_pylist()]
    summary = json.loads((run / "best_checkpoint_test_scores.json").read_text())
    settings = dict(checkpoint_sha=_sha(run / "selected.ckpt"), selected_update=summary["selected_update"],
                    batch_size=args.batch_size, samples=16, seed=42, workers=args.workers)
    hypotheses, fingerprints = prepare(run, output, rows, indices, settings)
    with closing(sqlite3.connect(output / "decoder.sqlite")) as db:
        with db:
            _state(db, {**settings, "prompts_sha": _sha(output / "prompts.json"),
                        "fingerprints_sha": _sha(output / "fingerprints.npy")})
            for i, (item, packed) in enumerate(zip(hypotheses, fingerprints, strict=True)):
                _insert_prompts(db, i, (c["formula"] for c in item["formula_candidates"]), [packed.tobytes()])
        total, done = db.execute("SELECT COUNT(*), COUNT(candidates) FROM decoder_inputs").fetchone()
        print(f"MS-GPT prompts saved: {done:,}/{total:,} already decoded", flush=True)
        if total > done:
            config = {"device": "cuda", "compile_backend": "eager", "generation": "cuda_graph_prefix"}
            decoder = _load_decoder(config, args.batch_size)
            _decode(db, SimpleNamespace(**settings), decoder)
            del decoder
        if db.execute("SELECT COUNT(*) FROM decoder_inputs WHERE candidates IS NULL").fetchone()[0]:
            raise RuntimeError("Incomplete MS-GPT decode")
        decoded = score(db, output, rows, indices, hypotheses, fingerprints, misses)
    report = {"settings": settings, "unique_prompts": total, "max_formulas_per_spectrum": 3, "scores": decoded}
    write_json(output / "structure_scores.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ARTIFACTS / "casmi_fragment_mist_full_12h")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output = args.output or args.run / "msgpt"
    if args.batch_size < 1 or args.workers < 1:
        parser.error("Batch size and number of workers must be positive")
    with run_lock(args.output / "decode.lock"):
        run_decoder(args)


if __name__ == "__main__":
    main()

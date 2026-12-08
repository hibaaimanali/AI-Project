"""Score formula-specific fingerprints from the released MIST encoder."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from SMILES_decoder_module.generate import MSGPTDecoder
from .analog_fingerprint import FORMULA_COUNT, NEIGHBORS, SEED, STUDENT, decode_arm
from .casmi_formula import parse_formula
from .casmi_library_benchmark import ARTIFACTS, DATA
from .casmi_scoring import RANK_LIMIT
from .data import FORMULA_COLUMN, PEAK_COLUMNS
from .finetune_data import _project_rows, write_json
from .mist_encoder import MistEncoder


RESULTS = Path("experiments/results")
REFERENCE = RESULTS / "analog_fp_smoke_buddy_formulas" / "molecules.json"
AUDIT = RESULTS / "msgpt_input_audit" / "fingerprints.npz"
MAX_HEAVY_COMBINATIONS = 250000
SPECTRUM_COLUMNS = ("precursor_mz", "adduct", "instrument_type", *PEAK_COLUMNS)


def safe_to_assign(formula):
    counts = parse_formula(formula)
    return bool(counts) and math.prod(n + 1 for element, n in counts.items() if element != "H") <= MAX_HEAVY_COMBINATIONS


def encode(rows, measured, fallback, checkpoint, threshold):
    encoder = MistEncoder(checkpoint, torch.device("cuda"), allow_negative=True)
    bits, prompt_ids, evidence = [], {}, [{} for _ in rows]
    features, pending = [], []
    for i, (row, spectrum) in enumerate(zip(rows, measured, strict=True)):
        for formula in dict.fromkeys(row["formulas"]):
            pos = len(bits)
            prompt_ids[i, formula] = pos
            bits.append(fallback[i])
            if safe_to_assign(formula):
                feature, reason = encoder.featurize({**spectrum, FORMULA_COLUMN: formula})
            else:
                feature, reason = None, "subformula_space_limit"
            if feature is None:
                evidence[i][formula] = dict(source="raw_peak_fallback", reason=reason)
            else:
                features.append(feature)
                pending.append((i, formula, pos))
                evidence[i][formula] = dict(source="formula_conditioned_mist", assigned_peaks=int(feature["num_peaks"]) - 1)
    for start in range(0, len(features), 16):
        probabilities = encoder.predict(features[start:start + 16])
        for (i, formula, pos), probability in zip(pending[start:start + 16], probabilities, strict=True):
            selected = probability > threshold
            if selected.any():
                bits[pos] = selected
            else:
                evidence[i][formula].update(source="raw_peak_fallback", reason="empty_fingerprint")
    return np.stack(bits), prompt_ids, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "buddy_conditioned_mist")
    parser.add_argument("--encoder", type=Path, default=ARTIFACTS / "mist_msg_aug.ckpt")
    parser.add_argument("--threshold", type=float, default=0.20)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("The fingerprint threshold must be between zero and one.")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cohort = json.loads(REFERENCE.read_text())
    ids = [row["source_row"] for row in cohort]
    ordered = np.asarray(sorted(ids))
    readings = [row for table in _project_rows(DATA, ordered, SPECTRUM_COLUMNS) for row in table.to_pylist()]
    by_id = dict(zip(ordered, readings, strict=True))
    spectra = [by_id[i] for i in ids]
    with np.load(AUDIT, allow_pickle=False) as audit:
        assert np.array_equal(audit["source_rows"], ids)
        fallback = audit["deployed"]
    print(f"Assigning peak subformulas for {len(cohort)} molecules with BUDDY formulas", flush=True)
    fingerprints, prompt_ids, evidence = encode(cohort, spectra, fallback, args.encoder, args.threshold)
    provenance = Counter(item["source"] for group in evidence for item in group.values())
    reasons = Counter(item["reason"] for group in evidence for item in group.values()
                      if item["source"] == "raw_peak_fallback")
    print(f"Fingerprint sources {dict(provenance)}. Fallback reasons {dict(reasons)}", flush=True)
    torch.cuda.empty_cache()
    decoder = MSGPTDecoder("cuda", STUDENT)
    decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=8, prefix_attention=True)
    order = sorted(range(len(cohort)), key=lambda i: not cohort[i].get("neighbors"))
    prompts = []
    for i in order:
        formulas = cohort[i]["formulas"]
        if not formulas:
            continue
        for slot in range(FORMULA_COUNT):
            formula = formulas[slot % len(formulas)]
            prompts.extend((i, formula, prompt_ids[i, formula]) for _ in range(NEIGHBORS))
    decoded = decode_arm(decoder, "buddy_conditioned_mist", fingerprints, prompts, cohort)
    ranks = [item["rank"] for item in decoded]
    hits = [rank for rank in ranks if rank and rank <= RANK_LIMIT]
    summary = dict(molecules=len(cohort), mrr_at_25=sum(1 / rank for rank in hits) / len(cohort),
                   exact_at_25=len(hits), exact_at_1=ranks.count(1),
                   draws=sum(r["draws"] for r in decoded), encoder=str(args.encoder), threshold=args.threshold,
                   true_formula_in_top_3=sum(row["truth_formula"] in row["formulas"] for row in cohort),
                   formula_fingerprint_sources=dict(provenance), fallback_reasons=dict(reasons),
                   molecules_with_conditioned_fingerprint=sum(any(item["source"] == "formula_conditioned_mist"
                                                                   for item in group.values()) for group in evidence))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "molecules.json", [
        dict(source_row=row["source_row"], key=row["key"], formulas=row["formulas"],
             formula_fingerprint_evidence=origin, **generated)
        for row, origin, generated in zip(cohort, evidence, decoded, strict=True)
    ])
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

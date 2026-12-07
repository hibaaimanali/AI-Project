"""Measure MS-GPT structure recovery with true fingerprints and inferred formulas."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from SMILES_decoder_module.generate import MSGPTDecoder
from .analog_fingerprint import FORMULA_COUNT, NEIGHBORS, SEED, STUDENT, decode_arm
from .analog_fingerprint_data import fingerprint
from .casmi_library_benchmark import DATA
from .casmi_scoring import RANK_LIMIT
from .finetune_data import LABEL, _project_rows, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("experiments/results")
    parser.add_argument("--reference", type=Path, default=base / "analog_fp_smoke_buddy_formulas" / "molecules.json")
    parser.add_argument("--output", type=Path, default=base / "msgpt_fingerprint_oracle")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--repair-inputs", type=Path,
                        help="Measure removal of extra MIST bits and restoration of missing bits separately.")
    inputs.add_argument("--hint-inputs", type=Path, help="Decode MIST fingerprints corrected by library evidence.")
    args = parser.parse_args()
    rows = json.loads(args.reference.read_text())
    source_rows = [row["source_row"] for row in rows]
    if args.hint_inputs:
        with np.load(args.hint_inputs, allow_pickle=False) as cached:
            if not np.array_equal(cached["source_rows"], source_rows):
                raise ValueError("Library hint rows do not match the generation cohort.")
            arms = {"library_hints": cached["hinted"]}
    else:
        indices = np.array(sorted(source_rows))
        labels = [row[LABEL] for table in _project_rows(DATA, indices, [LABEL]) for row in table.to_pylist()]
        fingerprints = {i: fingerprint(label) for i, label in zip(indices, labels, strict=True)}
        truth = np.stack([fingerprints[i] for i in source_rows]).astype(bool)
        arms = {"oracle": truth}
    if args.repair_inputs:
        with np.load(args.repair_inputs, allow_pickle=False) as cached:
            if not np.array_equal(cached["source_rows"], source_rows):
                raise ValueError("Fingerprint audit rows do not match the generation cohort.")
            if not np.array_equal(cached["target"], truth):
                raise ValueError("Cached training-convention labels differ from SMILES fingerprints.")
            deployed = cached["deployed"]
        arms = {"remove_extra": deployed & truth, "restore_missing": deployed | truth}

    # Match the original query order, formula allocation, and sampling batch sizes.
    order = sorted(range(len(rows)), key=lambda i: not rows[i]["neighbors"])
    prompts = [(i, rows[i]["formulas"][slot % len(rows[i]["formulas"])], None)
               for i in order if rows[i]["formulas"] for slot in range(FORMULA_COUNT) for _ in range(NEIGHBORS)]
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    decoder = MSGPTDecoder(device, STUDENT)
    decoder.enable_cached_generation("eager", cuda_graph=device == "cuda", graph_batch_size=8, prefix_attention=True)
    for name, bits in arms.items():
        generated = decode_arm(decoder, name, bits, prompts, rows, query_fingerprints=True)
        ranks = [result["rank"] for result in generated]
        hits = [rank for rank in ranks if rank and rank <= RANK_LIMIT]
        summary = dict(molecules=len(rows), fingerprint_source=name, formulas="inferred BUDDY with saved fallback",
                       true_formula_in_top_3=sum(r["truth_formula"] in r["formulas"] for r in rows),
                       mean_active_bits=float(bits.sum(axis=1).mean()), mrr_at_25=sum(1 / rank for rank in hits) / len(rows),
                       exact_at_25=len(hits), exact_at_1=ranks.count(1), draws=sum(result["draws"] for result in generated))
        output = args.output / name if args.repair_inputs else args.output
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "summary.json", summary)
        write_json(output / "molecules.json", [
            {**{k: row[k] for k in ("source_row", "key", "formulas", "truth_formula")}, **result}
            for row, result in zip(rows, generated, strict=True)
        ])
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

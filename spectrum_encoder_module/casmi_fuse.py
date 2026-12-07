"""Merge CASMI candidate lists by their strongest rank across decoder runs."""

import argparse
import csv
import json
from pathlib import Path

from .casmi_scoring import RANK_LIMIT
from .casmi_submission import SCHEMA, verify_csv
from .finetune_data import write_json


def fuse(arms):
    if not arms:
        raise ValueError("Provide at least one candidate list")
    molecules = list(arms[0])
    if not molecules:
        raise ValueError("Candidate lists must contain at least one molecule")
    if any(arm.keys() != arms[0].keys() for arm in arms[1:]):
        raise ValueError("Candidate lists must contain the same molecules")
    output = {}
    for molecule in molecules:
        candidates = {}
        for source, arm in enumerate(arms):
            seen = set()
            for rank, item in enumerate(arm[molecule], 1):
                key = item["key"]
                if key in seen:
                    raise ValueError(f"Duplicate connectivity in input {source + 1} for {molecule}")
                seen.add(key)
                if key not in candidates:
                    candidates[key] = {"key": key, "smiles": item["smiles"], "best_rank": rank,
                                       "source": source, "supporting_runs": 0}
                candidate = candidates[key]
                candidate["supporting_runs"] += 1
                if rank < candidate["best_rank"]:
                    candidate.update(smiles=item["smiles"], best_rank=rank, source=source)
        if not candidates:
            raise ValueError(f"No candidates for {molecule}")
        ranked = sorted(candidates.values(), key=lambda candidate: (
            candidate["best_rank"], -candidate["supporting_runs"], candidate["source"], candidate["key"],
        ))
        output[molecule] = ranked[:RANK_LIMIT]
    return output


def scores(ranked, truth):
    if ranked.keys() != truth.keys():
        raise ValueError("Ground truth and candidates must contain the same molecules")
    ranks = {}
    for molecule, candidates in ranked.items():
        label = truth[molecule]["label"]
        ranks[molecule] = next((rank for rank, item in enumerate(candidates[:RANK_LIMIT], 1)
                                if item["key"] == label), None)
    values = list(ranks.values())
    return {"molecules": len(values), "top1": values.count(1), "top25": sum(rank is not None for rank in values),
            "mrr_at_25": sum(1 / rank for rank in values if rank is not None) / len(values), "ranks": ranks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, nargs="+", help="Ranked candidate JSON files in tie-break order")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the fused submission")
    args = parser.parse_args()
    ranked = fuse([json.loads(path.read_text(encoding="utf-8")) for path in args.input])
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output / "submission.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(SCHEMA)
        writer.writerows((molecule, ";".join(item["smiles"] for item in candidates))
                         for molecule, candidates in ranked.items())
    summary = verify_csv(temporary, list(ranked))
    temporary.replace(args.output / "submission.csv")
    write_json(args.output / "ranked_candidates.json", ranked)
    write_json(args.output / "submission_report.json", {**summary, "inputs": [str(path) for path in args.input]})


if __name__ == "__main__":
    main()

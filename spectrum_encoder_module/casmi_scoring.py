"""CASMI connectivity matching and per-reading held-out analytics."""

from collections import Counter
from functools import lru_cache
import json

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize


RDKIT_VERSION = "2026.03.3"
RANK_LIMIT = 25
HIT_CUTOFFS = (1, 5, 10, RANK_LIMIT)
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=32768)
def connectivity_key(smiles):
    """Return the first InChIKey block after RDKit tautomer canonicalization."""
    if not smiles:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            return None
        key = Chem.MolToInchiKey(_TAUTOMERS.Canonicalize(mol))
    return key.split("-", 1)[0] if key else None


def normalize_competition_sample(sequence):
    """Prepare a decoded sample and its competition key in a ranking worker."""
    from SMILES_decoder_module.generate import normalize_sample

    candidate = normalize_sample(sequence)
    if candidate is not None:
        candidate["competition_key"] = connectivity_key(candidate["smiles"])
    return candidate


def score_reading(candidates, key, formula):
    ranked = candidates[:RANK_LIMIT]
    keys = [
        candidate["competition_key"] if "competition_key" in candidate else connectivity_key(candidate["smiles"])
        for candidate in ranked
    ]
    rank = next((i for i, guess in enumerate(keys, 1) if key and guess == key), None)
    return {
        "first_match_rank": rank,
        "reciprocal_rank": 1 / rank if rank else 0.0,
        "guesses": len(ranked),
        "valid_guesses": sum(key is not None for key in keys),
        "has_formula_match": any(candidate["formula"] == formula for candidate in ranked),
        "valid_samples": sum(candidate["count"] for candidate in candidates),
    }


class ReadingMetrics:
    def __init__(self):
        self.status = Counter()
        self.rank = Counter()
        self.fingerprint = Counter()
        self.totals = Counter()

    def add(self, reading):
        self.status[reading["status"]] += 1
        if "fingerprint" in reading:
            self.totals["encoded"] += 1
            self.fingerprint.update(reading["fingerprint"])
        if reading["competition_key"] is not None:
            self.totals["canonical_labels"] += 1
        score = reading.get("predicted")
        if score is None:
            return
        self.totals["scored"] += 1
        self.totals["guesses"] += score["guesses"]
        self.totals["valid_samples"] += score["valid_samples"]
        self.totals["formula_matches"] += score["has_formula_match"]
        self.totals["with_guesses"] += score["valid_guesses"] > 0
        if score["first_match_rank"] is not None:
            self.rank[score["first_match_rank"]] += 1

    def summary(self, samples, complete):
        rows, scored = sum(self.status.values()), self.totals["scored"]
        encoded, evaluated = self.totals["encoded"], self.status["evaluated"]
        hits = sum(self.rank.values())
        if complete and scored != rows:
            raise RuntimeError(f"Only {scored} of {rows} stored readings have scores.")
        return {
            "rows": rows,
            "scored_rows": scored,
            "canonical_labels": self.totals["canonical_labels"],
            "encoded": encoded,
            "encoded_rate": encoded / rows if rows else None,
            "decoder_eligible": evaluated,
            "decoder_eligible_rate": evaluated / rows if rows else None,
            "status_counts": dict(sorted(self.status.items())),
            "fingerprint": {key: value / encoded for key, value in self.fingerprint.items()},
            "with_guesses": self.totals["with_guesses"] if complete else None,
            "guess_coverage": self.totals["with_guesses"] / rows if complete and rows else None,
            "mean_guesses": self.totals["guesses"] / rows if complete and rows else None,
            "with_formula_match": self.totals["formula_matches"] if complete else None,
            "valid_sample_rate": self.totals["valid_samples"] / (samples * evaluated)
            if complete and evaluated else None,
            "mrr_at_25": sum(count / rank for rank, count in self.rank.items()) / rows
            if complete and rows else None,
            **{f"hits_at_{cutoff}": sum(count for rank, count in self.rank.items() if rank <= cutoff)
               if complete else None for cutoff in HIT_CUTOFFS},
            "misses_at_25": rows - hits if complete else None,
            "ranks": dict(sorted(self.rank.items())),
        }


def summarize_readings(connection, samples, complete):
    overall, by_adduct = ReadingMetrics(), {}
    for (payload,) in connection.execute("SELECT result FROM spectra ORDER BY row_index"):
        reading = json.loads(payload)
        overall.add(reading)
        adduct = reading["adduct"] or "(missing)"
        if adduct not in by_adduct:
            by_adduct[adduct] = ReadingMetrics()
        by_adduct[adduct].add(reading)
    return overall.summary(samples, complete), {
        adduct: metrics.summary(samples, complete) for adduct, metrics in sorted(by_adduct.items())
    }

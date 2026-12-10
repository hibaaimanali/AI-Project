"""Generate the official molecule-level CASMI CSV from unlabeled spectra."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from functools import lru_cache
from hashlib import file_digest
import json
import math
from pathlib import Path
import sqlite3
from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
import torch

from SMILES_decoder_module.fingerprint import FP_BITS, MORGAN
from SMILES_decoder_module.generate import MODEL_DIR
from .casmi_formula import formula_catalogue, infer_formulas
from .casmi_library import spectral_matches
from .casmi_scoring import RANK_LIMIT, RDKIT_VERSION, connectivity_key
from .casmi_structure_catalog import CATALOG_CUTOFF, CATALOG_FORMULAS, catalog_entries, merge_catalog, rank_catalog
from .finetune_data import write_json
from .full_pipeline import _decode_batches, _load_decoder
from .raw_inference import predict
from .wide_native_lock import run_lock


SCHEMA = ("molecule_id", "smiles")
INPUT_COLUMNS = ("molecule_id", "spectrum_id", "precursor_mz", "adduct", "ionization_mode",
                 "ms2_mzs", "ms2_normalized_intensities", "instrument_type", "collision_energy_ev")
OFFICIAL_OVERVIEW = "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview"
OFFICIAL_RULES = "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules"
OFFICIAL_METRIC = "https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank"


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sample_ids(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SCHEMA:
            raise ValueError("CASMI sample must contain molecule_id and smiles in that order")
        ids = [row["molecule_id"] for row in reader]
    if not ids or not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Sample molecule IDs must be unique and nonempty")
    return ids


def _fingerprints(path, count):
    with np.load(path, allow_pickle=False) as storage:
        positions = storage["row_index"]
        values = storage["fingerprint"]
        if (storage["input_readings"].item() != count or storage["fingerprint_bits"].item() != FP_BITS
                or storage["fingerprint_radius"].item() != 2 or positions.ndim != 1
                or values.shape != (len(positions), FP_BITS // 8) or values.dtype != np.uint8
                or positions.dtype.kind not in "iu" or len(np.unique(positions)) != len(positions)
                or np.any((positions < 0) | (positions >= count))):
            raise ValueError("Fingerprint cache has invalid positions or fingerprint metadata")
    packed = np.zeros((count, FP_BITS // 8), dtype=np.uint8)
    available = np.zeros(count, dtype=bool)
    packed[positions] = values
    available[positions] = True
    return packed, available


def _similarities(fingerprint, candidates):
    intersection = (fingerprint & candidates).sum(axis=1)
    union = (fingerprint | candidates).sum(axis=1)
    return intersection / union.clip(min=1)


def _representatives(packed, limit):
    if not len(packed):
        return [bytes(FP_BITS // 8)]
    binary = np.unpackbits(packed, axis=1).astype(bool)
    prevalence = binary.mean(axis=0)
    consensus = prevalence >= 0.5
    if not consensus.any():
        consensus = binary[np.argmax(binary.sum(axis=1))]
    selected = [consensus]
    left = list(range(len(binary)))
    while left and len(selected) < limit:
        existing = np.asarray(selected)
        index = min(left, key=lambda position: _similarities(binary[position], existing).max())
        left.remove(index)
        if not any(np.array_equal(binary[index], candidate) for candidate in selected):
            selected.append(binary[index])
    return list(dict.fromkeys(item.tobytes() for item in np.packbits(np.asarray(selected), axis=1)))


def _state(connection, settings):
    connection.execute("CREATE TABLE IF NOT EXISTS run_settings (id INTEGER PRIMARY KEY, config TEXT NOT NULL)")
    value = json.dumps(settings, sort_keys=True)
    connection.execute("INSERT OR IGNORE INTO run_settings VALUES (1, ?)", (value,))
    if connection.execute("SELECT config FROM run_settings WHERE id=1").fetchone()[0] != value:
        raise ValueError("Submission database already belongs to different inputs or sampling settings")
    connection.execute("CREATE TABLE IF NOT EXISTS decoder_inputs (id INTEGER PRIMARY KEY, formula TEXT NOT NULL, "
                       "fingerprint BLOB NOT NULL, candidates TEXT, UNIQUE (formula, fingerprint))")
    connection.execute("CREATE TABLE IF NOT EXISTS prompts (molecule_id TEXT, input_id INTEGER, PRIMARY KEY(molecule_id,input_id))")


def _insert_prompts(connection, molecule_id, formulas, fingerprints, *, conditioned=None):
    for formula in formulas:
        for fingerprint in fingerprints if conditioned is None else conditioned[formula]:
            connection.execute("INSERT OR IGNORE INTO decoder_inputs(formula,fingerprint) VALUES (?,?)", (formula, fingerprint))
            identifier = connection.execute("SELECT id FROM decoder_inputs WHERE formula=? AND fingerprint=?",
                                            (formula, fingerprint)).fetchone()[0]
            connection.execute("INSERT OR IGNORE INTO prompts VALUES (?,?)", (molecule_id, identifier))


def _decode(connection, args, decoder):
    total, completed = connection.execute("SELECT COUNT(*),COUNT(candidates) FROM decoder_inputs").fetchone()
    if completed == total:
        return
    last = connection.execute("SELECT MIN(id) FROM decoder_inputs WHERE candidates IS NULL").fetchone()[0] - 1
    config = {"decoder_batch_size": args.batch_size, "samples": args.samples, "seed": args.seed,
              "competition_scoring": True, "pending_candidates_only": True}
    progress = {"unique_decoder_inputs": total, "decoded_inputs": completed, "last_input_id": last}
    for ids, candidates in _decode_batches(connection, config, progress, decoder, args.workers):
        with connection:
            connection.executemany("UPDATE decoder_inputs SET candidates = ? WHERE id = ?",
                                   ((json.dumps(values, separators=(",", ":")), i) for i, values in zip(ids, candidates, strict=True)))
        completed += len(ids)
        if completed == total or (completed - len(ids)) // 320 != completed // 320:
            print(f"Decoded {completed:,}/{total:,} fingerprint/formula inputs", flush=True)


@lru_cache(maxsize=16384)
def _candidate_attributes(smiles, competition_key=None):
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        key = competition_key or connectivity_key(smiles)
        if molecule is None or not key:
            return None
        Chem.RemoveStereochemistry(molecule)
        exact_mass = rdMolDescriptors.CalcExactMolWt(molecule)
        return key, float(exact_mass), MORGAN.GetFingerprintAsNumPy(molecule).astype(bool)


def _rank(connection, molecule_id, packed, hypotheses, references, structures, *,
          use_cached_competition_keys=False, conditioned=None):
    binary = np.unpackbits(packed, axis=1).astype(bool)
    by_formula = (None if conditioned is None else
                  {formula: np.unpackbits(values, axis=1).astype(bool) for formula, values in conditioned.items()})
    formula_scores = {item["formula"]: item["score"] for item in hypotheses["formula_candidates"]}
    mass = hypotheses["neutral_mass"]
    unique = {}
    prompts = connection.execute("SELECT d.formula,d.candidates FROM prompts p JOIN decoder_inputs d ON d.id=p.input_id "
                                 "WHERE p.molecule_id=? ORDER BY d.id", (molecule_id,))
    for conditional_formula, serialized in prompts:
        for candidate in json.loads(serialized or "[]"):
            smiles = candidate["smiles"]
            if not smiles or ";" in smiles:
                continue
            cached_key = candidate.get("competition_key") if use_cached_competition_keys else None
            info = _candidate_attributes(smiles, cached_key)
            if info is None:
                continue
            key, exact_mass, fingerprint = info
            ppm = abs(mass - exact_mass) / mass * 1e6 if mass else 1e6
            fingerprints = binary if by_formula is None else by_formula[conditional_formula]
            agreement = _similarities(fingerprint, fingerprints) if len(fingerprints) else np.zeros(1)
            formula = candidate["formula"]
            evidence = formula_scores.get(formula, 0.0)
            exact_prompt = conditional_formula == formula
            candidate_score = (0.64 * (0.65 * agreement.mean() + 0.35 * agreement.max())
                               + 0.22 * math.exp(-min(ppm / 15, 60)) + 0.10 * evidence + 0.04 * exact_prompt)
            if key not in unique:
                unique[key] = {"key": key, "smiles": smiles, "formula": formula, "mass_error_ppm": ppm,
                               "base_score": float(candidate_score), "draws": int(candidate["count"]), "prompt_count": 1}
            else:
                record = unique[key]
                record["draws"] += int(candidate["count"])
                record["prompt_count"] += 1
                if candidate_score > record["base_score"]:
                    record.update(smiles=smiles, formula=formula, mass_error_ppm=ppm, base_score=float(candidate_score))
    for spectral_score, cosine, _, smiles in references:
        info = _candidate_attributes(smiles)
        if info is None or ";" in smiles:
            continue
        key, exact_mass, _ = info
        ppm = abs(mass - exact_mass) / mass * 1e6 if mass else 1e6
        if mass and ppm > 25:
            continue
        record = unique.setdefault(key, {"key": key, "smiles": smiles, "mass_error_ppm": ppm,
                                         "base_score": 0.0, "draws": 0, "prompt_count": 0})
        record["library_cosine"] = max(record.get("library_cosine", 0.0), cosine)
        record["library_quality"] = max(record.get("library_quality", 0.0), spectral_score)
        if "formula" not in record:
            record["formula"] = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))

    for formula, smiles in structures:
        info = _candidate_attributes(smiles)
        if info is None or ";" in smiles:
            continue
        key, exact_mass, fingerprint = info
        ppm = abs(mass - exact_mass) / mass * 1e6
        if ppm > 20:
            continue
        fingerprints = binary if by_formula is None else by_formula[formula]
        matches = _similarities(fingerprint, fingerprints) if len(fingerprints) else np.zeros(1)
        agreement = 0.65 * matches.mean() + 0.35 * matches.max()
        record = unique.setdefault(key, {"key": key, "smiles": smiles, "formula": formula,
                                         "mass_error_ppm": ppm, "base_score": 0.0,
                                         "draws": 0, "prompt_count": 0})
        structure_score = 0.64 * agreement + 0.22 * math.exp(-ppm / 15) + 0.10 * formula_scores[formula]
        record["base_score"] = max(record["base_score"], float(structure_score))

    for item in unique.values():
        item["rank_score"] = item["base_score"] + min(0.06, 0.013 * math.log1p(item["draws"]))
        if mass and item["mass_error_ppm"] > 20:
            item["rank_score"] -= 0.35
        if item.get("library_cosine", 0.0) >= 0.70:
            item["rank_score"] = 1.0 + item["library_quality"] + 0.10 * item["rank_score"]
        elif "library_quality" in item:
            item["rank_score"] += 0.35 * item["library_quality"]
    return sorted(unique.values(), key=lambda item: (-item["rank_score"], item["key"]))[:RANK_LIMIT]


def _training_structures(training, hypotheses):
    requested = {item["formula"] for value in hypotheses.values() if value["neutral_mass"]
                 for item in value["formula_candidates"] if item["mass_error_ppm"] <= 20}
    required = pa.array(sorted(requested), type=pa.string())
    structures = defaultdict(set)
    with pq.ParquetFile(training) as source:
        for batch in source.iter_batches(batch_size=65536, columns=["molecular_formula", "normalized_smiles"]):
            rows = batch.filter(pc.is_in(batch.column(0), value_set=required))
            for formula, smiles in zip(rows.column(0).to_pylist(), rows.column(1).to_pylist(), strict=True):
                if smiles:
                    structures[formula].add(smiles)
    return {formula: sorted(values) for formula, values in structures.items()}


def _training_fallback(training, molecules, formulas, fingerprints):
    """Supply training-library candidates if the decoder returns none for a molecule."""
    requested = {item["formula"] for molecule in molecules for item in formulas[molecule]["formula_candidates"]}
    pool = defaultdict(dict)
    general = {}
    with pq.ParquetFile(training) as source:
        for batch in source.iter_batches(batch_size=65536, columns=["molecular_formula", "normalized_smiles"]):
            for formula, smiles in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
                group = pool[formula] if formula in requested and len(pool[formula]) < RANK_LIMIT else None
                if smiles and (group is not None or len(general) < RANK_LIMIT):
                    key = connectivity_key(smiles)
                    if key:
                        if group is not None:
                            group.setdefault(key, smiles)
                        if len(general) < RANK_LIMIT:
                            general.setdefault(key, smiles)
            if len(general) == RANK_LIMIT and all(len(pool[formula]) == RANK_LIMIT for formula in requested):
                break
    for molecule in molecules:
        hypothesis = formulas[molecule]
        mass = hypothesis["neutral_mass"]
        binary = np.unpackbits(fingerprints[molecule], axis=1).astype(bool)
        relevant = {key: smiles for item in hypothesis["formula_candidates"] for key, smiles in pool[item["formula"]].items()}
        results = []
        for key, smiles in (relevant or general).items():
            info = _candidate_attributes(smiles)
            if info is None or ";" in smiles:
                continue
            _, exact_mass, bits = info
            ppm = abs(mass - exact_mass) / mass * 1e6 if mass else 1e6
            agreement = _similarities(bits, binary).mean() if len(binary) else 0.0
            results.append({"key": key, "smiles": smiles, "mass_error_ppm": ppm,
                            "rank_score": float(agreement + 0.25 * math.exp(-min(ppm / 15, 60)))})
        yield molecule, sorted(results, key=lambda row: (-row["rank_score"], row["key"]))[:RANK_LIMIT]


def verify_csv(path, ids):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SCHEMA:
            raise ValueError("Invalid submission header")
        rows = list(reader)
    if [row["molecule_id"] for row in rows] != ids or any(set(row) != set(SCHEMA) for row in rows):
        raise ValueError("Submission IDs/order/field count differ from the sample")
    counts = []
    for row in rows:
        values = (row["smiles"] or "").split(";")
        keys = [connectivity_key(value) for value in values]
        if len(values) > RANK_LIMIT or not all(keys) or len(set(keys)) != len(keys):
            raise ValueError(f"Invalid, empty, or duplicate candidate for {row['molecule_id']}")
        counts.append(len(values))
    return {"rows": len(rows), "candidate_count": sum(counts), "min_candidates_per_molecule": min(counts),
            "max_candidates_per_molecule": max(counts), "molecules_with_25_candidates": counts.count(RANK_LIMIT),
            "valid_smiles_and_unique_tautomer_connectivity": True, "exact_sample_order": True}


def _formula_source(args):
    explicit = getattr(args, "formula_source", None)
    if explicit:
        return explicit
    if any(getattr(args, name, None) for name in
           ("formula_checkpoint", "formula_backbone", "formula_metadata", "formula_priors")):
        return "mist"
    if getattr(args, "buddy_data_dir", None):
        return "buddy"
    local_data = Path(__file__).resolve().parent / "artifacts" / "pretrained_tools" / "buddy_data"
    return "buddy" if local_data.is_dir() else "heuristic"


def _conditioned_fingerprints(rows, by_molecule, formulas, checkpoint, device, batch_size=64, *,
                              catalog_fingerprints=None):
    """Encode measured readings separately for every ranked formula hypothesis."""
    from .casmi_formula import parse_formula
    from .data import FORMULA_COLUMN
    from .mist_encoder import MistEncoder

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("architecture") != "mist_student":
        raise ValueError("Formula-conditioned inference requires a distilled MIST student checkpoint")
    threshold = float(payload["selection"]["validation"]["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("MIST checkpoint has an invalid fingerprint threshold")
    encoder = MistEncoder(checkpoint, device, payload=payload)
    del payload
    groups = {key: {item["formula"]: [] for item in hypotheses["formula_candidates"]}
              for key, hypotheses in formulas.items()}
    skipped = Counter()
    features, destinations = [], []

    def flush():
        if features:
            probabilities = encoder.predict(features)
            for p, (destination, catalog_destination) in zip(probabilities, destinations, strict=True):
                bits = p >= threshold
                if bits.any():
                    destination.append(np.packbits(bits))
                else:
                    skipped["empty_fingerprint"] += 1
                if catalog_destination is not None:
                    catalog_bits = p > CATALOG_CUTOFF
                    if catalog_bits.any():
                        catalog_destination.append(np.packbits(catalog_bits))
            features.clear()
            destinations.clear()

    for key, hypotheses in groups.items():
        for formula, destination in hypotheses.items():
            counts = parse_formula(formula)
            # Limit the heavy-element enumeration used by both adduct assignment paths.
            if not counts or math.prod(count + 1 for element, count in counts.items()
                                       if element != "H") > 250_000:
                skipped["subformula_space_limit"] += len(by_molecule[key])
                continue
            for position in by_molecule[key]:
                feature, reason = encoder.featurize({**rows[position], FORMULA_COLUMN: formula})
                if feature is None:
                    skipped[reason] += 1
                    continue
                features.append(feature)
                catalog_destination = catalog_fingerprints[key].get(formula) if catalog_fingerprints is not None else None
                destinations.append((destination, catalog_destination))
                if len(features) == batch_size:
                    flush()
    flush()
    packed = {key: {formula: np.asarray(bits, dtype=np.uint8).reshape(-1, FP_BITS // 8)
                    for formula, bits in hypotheses.items()} for key, hypotheses in groups.items()}
    stats = {"parameters": encoder.parameter_count, "threshold": threshold,
             "encoded_reading_formula_pairs": sum(len(bits) for group in packed.values() for bits in group.values()),
             "formula_only_hypotheses": sum(not len(bits) for group in packed.values() for bits in group.values()),
             "skipped_reading_formula_pairs": dict(sorted(skipped.items()))}
    return packed, stats


def run(args):
    began = monotonic()
    result = args.output / "submission.csv"
    formula_source = _formula_source(args)
    buddy_settings = None
    if formula_source == "buddy":
        from .buddy_formula import DEFAULT_BUDDY_DATA, model_identity

        buddy_data = getattr(args, "buddy_data_dir", None) or DEFAULT_BUDDY_DATA
        buddy_settings = model_identity(buddy_data)
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise RuntimeError(f"Kaggle's CASMI metric uses RDKit {RDKIT_VERSION}; loaded {rdBase.rdkitVersion}")
    with pq.ParquetFile(args.data) as source:
        columns = [name for name in INPUT_COLUMNS if name in source.schema_arrow.names]
        if "molecule_id" not in columns:
            raise ValueError("Competition test table is missing molecule_id")
        rows = source.read(columns=columns).to_pylist()
    by_molecule = defaultdict(list)
    for index, row in enumerate(rows):
        for name in INPUT_COLUMNS:
            row.setdefault(name, None)
        if not row["molecule_id"]:
            raise ValueError("Competition test table contains a missing molecule ID")
        by_molecule[row["molecule_id"]].append(index)
    sample = sample_ids(args.sample) if args.sample and args.sample.is_file() else []
    ids = sample if set(sample) == set(by_molecule) else list(by_molecule)
    conditioned_mist = getattr(args, "conditioned_mist", False)
    structure_catalog = getattr(args, "structure_catalog", None)
    fp_path = None
    if not conditioned_mist:
        fp_path = args.fingerprints or args.output / "competition_fingerprints.npz"
        if not fp_path.exists():
            predict(args.data, args.checkpoint, fp_path, torch.device("cuda"))
        all_packed, available = _fingerprints(fp_path, len(rows))
        print(f"CASMI_INPUTS {len(ids)} molecules, {len(rows)} spectra, {available.sum()} usable fingerprints", flush=True)
        packed_by_molecule = {key: all_packed[positions][available[positions]] for key, positions in by_molecule.items()}
    decoder_checkpoint = getattr(args, "decoder_checkpoint", None) or MODEL_DIR / "ms_gpt_mlm.pt"
    settings = {"test_sha256": _sha(args.data), "training_sha256": _sha(args.training),
                "sample_sha256": _sha(args.sample) if args.sample and args.sample.is_file() else None,
                "fingerprints_sha256": _sha(fp_path) if fp_path is not None else None,
                "encoder_sha256": _sha(args.checkpoint),
                "decoder_sha256": _sha(decoder_checkpoint), "formula_limit": args.formulas,
                "fingerprints_per_molecule": args.representatives, "seed": args.seed, "samples_per_prompt": args.samples,
                "decoder_batch_size": args.batch_size, "rdkit": rdBase.rdkitVersion, "device": "cuda",
                "ranking": "spectral-library-and-mass-v1"}
    if conditioned_mist:
        settings["fingerprint_conditioning"] = "per_formula_mist_student_v1"
        print(f"CASMI_INPUTS {len(ids)} molecules, {len(rows)} spectra", flush=True)
    if structure_catalog is not None:
        if not conditioned_mist:
            raise ValueError("Catalog retrieval needs formula-conditioned MIST scores")
        settings["structure_catalog"] = {"sha256": _sha(structure_catalog), "fingerprint_cutoff": CATALOG_CUTOFF,
                                         "formula_limit": CATALOG_FORMULAS, "ranking": "tanimoto_then_interleave_v1"}
    if args.generation != "cuda_graph_prefix":
        settings["generation"] = args.generation
    formula_checkpoint = getattr(args, "formula_checkpoint", None)
    formula_checkpoint = formula_checkpoint if formula_source == "mist" else None
    if buddy_settings:
        settings["formula_ranker"] = buddy_settings
    if formula_checkpoint:
        settings["formula_ranker"] = {
            "checkpoint_sha256": _sha(formula_checkpoint),
            "backbone_sha256": _sha(args.formula_backbone),
            "metadata_sha256": _sha(args.formula_metadata),
            "prior_sha256": _sha(args.formula_priors) if args.formula_priors else None,
            "prior_weight": args.formula_prior_weight,
        }
    formula_manifest = args.output / "formula_hypotheses.json"
    if formula_manifest.exists():
        saved = json.loads(formula_manifest.read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            raise ValueError("Formula hypotheses belong to another set of inputs or settings")
        formulas = saved["molecules"]
    else:
        catalogue = formula_catalogue(args.training)
        if formula_source == "buddy":
            from .buddy_formula import annotate, infer_buddy_formulas

            buddy_evidence = annotate(rows, buddy_data)
        if formula_checkpoint:
            from .casmi_formula_priors import FormulaMassIndex, load_formula_support
            from .casmi_fragment_mist import MoleculeFormulaRanker
            support = load_formula_support(args.formula_priors) if args.formula_priors else {}
            external_index = FormulaMassIndex(support) if args.formula_priors else None
            rank_formulas = MoleculeFormulaRanker(formula_checkpoint, args.formula_backbone, args.formula_metadata,
                                                  torch.device("cuda"))
        formulas = {}
        for index, molecule_id in enumerate(ids, start=1):
            positions = by_molecule[molecule_id]
            readings = [rows[i] for i in positions]
            limit = args.formulas + 8
            if formula_source == "buddy":
                hypotheses = infer_buddy_formulas(readings, [buddy_evidence[i] for i in positions],
                                                 catalogue, limit, args.formulas)
            else:
                hypotheses = infer_formulas(readings, catalogue, max(24, limit) if formula_checkpoint else limit,
                                            external_index=external_index if formula_checkpoint else None)
            if formula_checkpoint:
                ranked = hypotheses["formula_candidates"][:limit]
                if hypotheses["neutral_mass"] is not None:
                    ranked = rank_formulas(readings, hypotheses, limit, support, args.formula_prior_weight)
                hypotheses["formula_candidates"] = ranked
            formulas[molecule_id] = hypotheses
            if index % 50 == 0:
                print(f"Inferred measured-mass hypotheses for {index:,}/{len(ids):,} molecules", flush=True)
        write_json(formula_manifest, {"settings": settings, "molecules": formulas})
        if formula_checkpoint:
            del rank_formulas
            torch.cuda.empty_cache()

    out_db = args.output / "decoder_inputs.sqlite"
    conditioned, conditioned_prompts, mist_stats = {}, {}, None
    catalog_ranked = {}
    if conditioned_mist:
        retrieval_fingerprints = None
        if structure_catalog is not None:
            retrieval_fingerprints = {
                key: {item["formula"]: [] for item in value["formula_candidates"][:CATALOG_FORMULAS]}
                for key, value in formulas.items()
            }
        conditioned, mist_stats = _conditioned_fingerprints(
            rows, by_molecule, formulas, args.checkpoint, "cuda", catalog_fingerprints=retrieval_fingerprints)
        print(f"Distilled MIST encoded {mist_stats['encoded_reading_formula_pairs']:,} reading/formula pairs "
              f"at threshold {mist_stats['threshold']:g}", flush=True)
        packed_by_molecule = {
            key: np.concatenate(list(group.values())) if group else np.empty((0, FP_BITS // 8), dtype=np.uint8)
            for key, group in conditioned.items()
        }
        conditioned_prompts = {key: {formula: _representatives(bits, args.representatives)
                                     for formula, bits in group.items()} for key, group in conditioned.items()}
        torch.cuda.empty_cache()
        if retrieval_fingerprints is not None:
            entries = catalog_entries(structure_catalog, {f for group in retrieval_fingerprints.values() for f in group})
            catalog_ranked = {
                key: rank_catalog(entries, group, formulas[key]["neutral_mass"])
                for key, group in retrieval_fingerprints.items()
            }
            print(f"Catalog retrieval at {CATALOG_CUTOFF:g}: "
                  f"{sum(bool(ranked) for ranked in catalog_ranked.values()):,}/{len(ids):,} molecules", flush=True)
    representative = {key: _representatives(bits, args.representatives) for key, bits in packed_by_molecule.items()
                      if not conditioned_mist}
    reference_matches = spectral_matches(args.training,
                                         {key: [rows[i] for i in positions] for key, positions in by_molecule.items()})
    structures_by_formula = _training_structures(args.training, formulas)
    print(f"Spectral library matches for {len(reference_matches):,}/{len(ids):,} molecules; "
          f"{sum(map(len, structures_by_formula.values())):,} mass-compatible library structures", flush=True)
    structures = {key: [(item["formula"], smiles) for item in value["formula_candidates"]
                        if item["formula"] in structures_by_formula and value["neutral_mass"]
                        and item["mass_error_ppm"] <= 20 for smiles in structures_by_formula[item["formula"]]]
                  for key, value in formulas.items()}
    decoder = None
    with closing(sqlite3.connect(out_db, timeout=60)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        with connection:
            _state(connection, settings)
            for molecule_id in ids:
                candidates = formulas[molecule_id]["formula_candidates"]
                _insert_prompts(connection, molecule_id, [item["formula"] for item in candidates[:args.formulas]],
                                representative.get(molecule_id), conditioned=conditioned_prompts.get(molecule_id))
        for pass_index in range(2):
            if connection.execute("SELECT 1 FROM decoder_inputs WHERE candidates IS NULL LIMIT 1").fetchone():
                if decoder is None:
                    decoder = _load_decoder({"device": "cuda", "compile_backend": "eager",
                                             "generation": args.generation,
                                             "decoder_checkpoint": {"path": decoder_checkpoint}},
                                            args.batch_size)
                _decode(connection, args, decoder)
            print(f"Ranking structures for {len(ids):,} molecules (pass {pass_index + 1})", flush=True)
            candidates = {molecule_id: _rank(connection, molecule_id, packed_by_molecule[molecule_id], formulas[molecule_id],
                                             reference_matches.get(molecule_id, ()), structures[molecule_id],
                                             use_cached_competition_keys=True, conditioned=conditioned.get(molecule_id))
                          for molecule_id in ids}
            short = [molecule_id for molecule_id in ids
                     if sum(row["mass_error_ppm"] <= 20 for row in candidates[molecule_id]) < 5]
            if not short or pass_index == 1:
                break
            with connection:
                for molecule_id in short:
                    more = formulas[molecule_id]["formula_candidates"][args.formulas:]
                    _insert_prompts(connection, molecule_id, [item["formula"] for item in more],
                                    representative.get(molecule_id), conditioned=conditioned_prompts.get(molecule_id))
        prompts, decoded = connection.execute("SELECT COUNT(*),COUNT(candidates) FROM decoder_inputs").fetchone()
    if structure_catalog is not None:
        candidates = {key: merge_catalog(ranked, catalog_ranked[key]) for key, ranked in candidates.items()}
    empty = [molecule_id for molecule_id in ids if not candidates[molecule_id]]
    if empty:
        print(f"Using training-library fallback for {len(empty)} molecules", flush=True)
        candidates.update(_training_fallback(args.training, empty, formulas, packed_by_molecule))
    temporary = result.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCHEMA, lineterminator="\n")
        writer.writeheader()
        for molecule_id in ids:
            writer.writerow({"molecule_id": molecule_id, "smiles": ";".join(row["smiles"] for row in candidates[molecule_id])})
    verified = verify_csv(temporary, ids)
    temporary.replace(result)
    write_json(args.output / "ranked_candidates.json", candidates)
    report = {"submission": str(result.resolve()), "submission_sha256": _sha(result), **verified, "settings": settings,
              "formula_source": formula_source,
              "fingerprint_source": "provided_cache" if args.fingerprints else "custom_raw_peak_encoder",
              "test_spectra": len(rows), "decoded_prompts": decoded, "prompts": prompts, "decoding_draws": prompts * args.samples,
              "candidate_within_15_ppm": sum(any(row["mass_error_ppm"] <= 15 for row in candidates[i]) for i in ids),
              "first_candidate_within_15_ppm": sum(1 for i in ids if candidates[i][0]["mass_error_ppm"] <= 15),
              "molecules_with_spectral_library_matches": len(reference_matches),
              "first_candidate_with_library_cosine_at_least_0_70": sum(
                  1 for i in ids if candidates[i][0].get("library_cosine", 0.0) >= 0.70),
              "method": f"{formula_source} formula ranking, Morgan fingerprint conditioning, MS-GPT generation, "
                        "spectral-library retrieval, and joint candidate ranking.",
              "official_sources": [OFFICIAL_OVERVIEW, OFFICIAL_RULES, OFFICIAL_METRIC], "seconds": monotonic() - began}
    if formula_source == "buddy":
        report["molecules_with_buddy_formulas"] = sum(item["formula_source"] == "buddy" for item in formulas.values())
        report["molecules_with_formula_fallback"] = sum(
            item["formula_source"] == "heuristic_fallback" or
            any(candidate.get("formula_source") == "heuristic_fallback" for candidate in item["formula_candidates"])
            for item in formulas.values()
        )
    if mist_stats is not None:
        report.update(fingerprint_source="formula_conditioned_mist_student", mist=mist_stats)
        if decoder is not None:
            report["decoder_parameters"] = sum(parameter.numel() for parameter in decoder.model.parameters())
    if structure_catalog is not None:
        report["structure_catalog"] = {
            "fingerprint_cutoff": CATALOG_CUTOFF, "formula_limit": CATALOG_FORMULAS,
            "molecules_with_ranked_candidates": sum(bool(ranked) for ranked in catalog_ranked.values()),
            "molecules_with_submitted_catalog_candidates": sum(
                any("catalog_rank" in row for row in ranked) for ranked in candidates.values()),
            "submitted_catalog_candidates": sum("catalog_rank" in row for ranked in candidates.values() for row in ranked),
        }
        write_json(args.output / "catalog_ranked_candidates.json", catalog_ranked)
    write_json(args.output / "submission_report.json", report)
    print(f"Verified {verified['rows']} molecules and {verified['candidate_count']:,} candidates in {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "training", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--fingerprints", type=Path)
    parser.add_argument("--conditioned-mist", action="store_true",
                        help="Assign peaks and encode a distilled MIST fingerprint for every inferred formula")
    parser.add_argument("--structure-catalog", type=Path,
                        help="Offline COCONUT and PubChemLite index for direct fingerprint retrieval")
    parser.add_argument("--decoder-checkpoint", type=Path)
    parser.add_argument("--formula-source", choices=("buddy", "mist", "heuristic"),
                        help="Formula ranker. Uses BUDDY when local assets are present, or the heuristic otherwise.")
    parser.add_argument("--buddy-data-dir", type=Path, help="Folder containing the pretrained BUDDY ranking assets")
    parser.add_argument("--formula-checkpoint", type=Path, help="Enable learned Fragment MIST formula ranking")
    parser.add_argument("--formula-backbone", type=Path, help="Native MIST base checkpoint for the formula ranker")
    parser.add_argument("--formula-metadata", type=Path, help="Encoder metadata JSON containing the adduct mapping")
    parser.add_argument("--formula-priors", type=Path, help="Optional offline formula-only catalog index")
    parser.add_argument("--formula-prior-weight", type=float, default=0.0, help="Maximum catalog bonus in logit units")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--formulas", type=int, default=5)
    parser.add_argument("--representatives", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--generation", choices=("cuda_graph_prefix", "cached"), default="cuda_graph_prefix")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    mist_options = any((args.formula_checkpoint, args.formula_backbone, args.formula_metadata, args.formula_priors))
    args.formula_source = _formula_source(args)
    if args.conditioned_mist and args.fingerprints:
        parser.error("--conditioned-mist cannot use a precomputed reading-level fingerprint file")
    if args.structure_catalog and not args.conditioned_mist:
        parser.error("--structure-catalog requires --conditioned-mist")
    if args.buddy_data_dir and args.formula_source != "buddy":
        parser.error("--buddy-data-dir requires the BUDDY formula source")
    if mist_options and args.formula_source != "mist":
        parser.error("Fragment MIST formula options require --formula-source mist")
    if args.formula_source == "mist" and not all(
        (args.formula_checkpoint, args.formula_backbone, args.formula_metadata)
    ):
        parser.error("Formula ranking requires --formula-checkpoint, --formula-backbone and --formula-metadata")
    if not math.isfinite(args.formula_prior_weight) or args.formula_prior_weight < 0:
        parser.error("--formula-prior-weight must be finite and nonnegative")
    if min(args.samples, args.formulas, args.representatives, args.batch_size) < 1 or args.workers < 0:
        parser.error("Positive sample, formula, fingerprint and batch counts are required")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with run_lock(args.output / "submission.lock"):
        run(args)


if __name__ == "__main__":
    main()

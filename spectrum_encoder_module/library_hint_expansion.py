"""Test broader retrieval and cross-reference support with a fixed MS-GPT budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import rdBase
import torch

from SMILES_decoder_module.generate import MSGPTDecoder
from .analog_fingerprint import FORMULA_COUNT, NEIGHBORS, SEED, STUDENT, decode_arm
from .casmi_library_benchmark import DATA, MEASUREMENTS
from .casmi_scoring import RANK_LIMIT, connectivity_key
from .finetune_data import KEY, LABEL, _project_rows, write_json
from .library_hint_smoke import fragment_support, training_matches
from .library_mist_train import HintData, new_model, probabilities
from .msgpt_input_audit import bit_counts, predictions
from .peak_group_data import sources
from .peak_group_mist import load_model


RESULTS = Path("experiments/results")
TRAINED = Path("spectrum_encoder_module/artifacts/library_mist_5h_dec08")


def prepare(output, validation, test):
    rows = validation + test
    ids = [row["source_row"] for row in rows]
    indices = np.asarray(sorted(ids))
    records = [record for part in _project_rows(DATA, indices, [*MEASUREMENTS, KEY, LABEL])
               for record in part.to_pylist()]
    by_source = dict(zip(indices, records, strict=True))
    readings = [by_source[index] for index in ids]
    excluded = {row[KEY] for row in readings} | {connectivity_key(row[LABEL]) for row in readings}
    print(f"Searching up to 12 references for {len(readings)} held-out readings", flush=True)
    spectra, matches = training_matches(DATA, readings, excluded, max_neighbors=12, min_score=0.45)
    single, corroborated = [], []
    neighbors = []
    with rdBase.BlockLogs():
        for row, spectrum, group in zip(readings, spectra, matches, strict=True):
            ordered = sorted(group, key=lambda key: -group[key][0])
            signals = np.stack([fragment_support(row, spectrum, {key: group[key]}) for key in ordered]) if ordered else None
            if signals is None:
                primary = second = fragment_support(row, spectrum, {})
            else:
                primary = signals.max(axis=0)
                second = np.partition(signals, -2, axis=0)[-2] if len(signals) >= 2 else np.zeros_like(primary)
            single.append(primary)
            corroborated.append(second)
            neighbors.append(len(ordered))
    np.savez_compressed(output / "evidence.npz", source_rows=ids, strongest=np.stack(single),
                        second=np.stack(corroborated), neighbors=neighbors)
    print(f"Retrieved for {np.count_nonzero(neighbors)}/{len(readings)} readings", flush=True)


def choose_shift(probability, target, strongest, second, threshold):
    logits = logit(probability)
    best = None
    for multiplier in (4, 8, 12, 16, 24):
        for agreement in (0.0, 0.5, 1.0, 2.0):
            candidate = logits + multiplier * (strongest + agreement * second) > logit(threshold)
            metrics = bit_counts(candidate, target)
            score = metrics["tanimoto"] + 0.10 * metrics["recall"]
            if best is None or score > best["selection_score"]:
                best = dict(selection_score=score, multiplier=multiplier, agreement=agreement, **metrics)
    return best


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def matched_structure(decoder, rows, bits, label, output):
    order = sorted(range(len(rows)), key=lambda i: not rows[i].get("neighbors"))
    prompts = [(i, rows[i]["formulas"][slot % len(rows[i]["formulas"])], None)
               for i in order if rows[i]["formulas"] for slot in range(FORMULA_COUNT) for _ in range(NEIGHBORS)]
    decoded = decode_arm(decoder, label, bits, prompts, rows, query_fingerprints=True)
    rank = [item["rank"] for item in decoded]
    hits = [value for value in rank if value and value <= RANK_LIMIT]
    write_json(output / f"{label}_molecules.json", [
        dict(source_row=row["source_row"], key=row["key"], formulas=row["formulas"], **item)
        for row, item in zip(rows, decoded, strict=True)
    ])
    return dict(mrr_at_25=sum(1 / r for r in hits) / len(rows), exact_at_25=len(hits),
                exact_at_1=rank.count(1), draws=sum(r["draws"] for r in decoded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "expanded_library_hints")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    validation = json.loads((TRAINED / "confirmation" / "recall_tversky" / "molecules.json").read_text())
    test = json.loads((RESULTS / "analog_fp_smoke_buddy_formulas" / "molecules.json").read_text())
    if not (output / "evidence.npz").exists():
        prepare(output, validation, test)
    if args.prepare_only:
        return
    with np.load(output / "evidence.npz", allow_pickle=False) as data:
        assert np.array_equal(data["source_rows"], [r["source_row"] for r in validation + test])
        first, second, neighbors = data["strongest"], data["second"], data["neighbors"]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    data = sources()
    valid = HintData(data["validation"], [TRAINED / "validation.npz"])
    by_source = {int(i): j for j, i in enumerate(data["validation"].data["source_rows"][valid.indices])}
    valid = valid.subset([by_source[row["source_row"]] for row in validation])
    held = HintData(data["test"], [TRAINED / "test.npz"])
    assert np.array_equal(held.source.data["source_rows"][held.indices], [r["source_row"] for r in test])
    n = len(validation)
    mist, threshold = load_model()
    mist.eval()
    p, target = predictions(mist, valid.source, valid.indices)
    del mist
    selected = choose_shift(p, target, first[:n], second[:n], threshold)
    with np.load(RESULTS / "msgpt_input_audit" / "fingerprints.npz", allow_pickle=False) as audit:
        assert np.array_equal(audit["source_rows"], [r["source_row"] for r in test])
        simple = (logit(audit["probabilities"]) + selected["multiplier"] *
                  (first[n:] + selected["agreement"] * second[n:])) > logit(threshold)
        target = audit["target"]
    trained = new_model()
    checkpoint = torch.load(TRAINED / "best_structure.pt", weights_only=True, map_location="cpu", mmap=True)
    trained.load_state_dict(checkpoint["model"])
    trained_threshold = checkpoint["inference_threshold"]
    validation_choices = []
    for agreement in (0.0, 0.5, 1.0):
        valid.hints = (first[:n] + agreement * second[:n]).clip(0, 1).astype(np.float16)
        p, vtarget = probabilities(trained, valid, 16)
        score = bit_counts(p > trained_threshold, vtarget)
        validation_choices.append(dict(agreement=agreement, **score))
    agreement = max(validation_choices, key=lambda value: value["tanimoto"] + 0.10 * value["recall"])["agreement"]
    held.hints = (first[n:] + agreement * second[n:]).clip(0, 1).astype(np.float16)
    p, expected = probabilities(trained, held, 16)
    assert np.array_equal(target, expected)
    trained_bits = p > trained_threshold
    del trained, checkpoint
    torch.cuda.empty_cache()

    reference = RESULTS / "training_library_hint_smoke" / "fingerprints.npz"
    with np.load(reference, allow_pickle=False) as old:
        assert np.array_equal(old["source_rows"], [row["source_row"] for row in test])
        older = old["support"] > 0
    coverage = dict(with_analog=int((neighbors[n:] > 0).sum()), with_fragment_evidence=int(first[n:].any(1).sum()),
                    with_corroborated_bits=int(second[n:].any(1).sum()), references=int(neighbors[n:].sum()))
    with np.load(RESULTS / "msgpt_input_audit" / "fingerprints.npz", allow_pickle=False) as audit:
        missed = target & ~audit["deployed"]
        coverage.update(prior_supported_true_missing=int((older & missed).sum()),
                        expanded_supported_true_missing=int(((first[n:] > 0) & missed).sum()),
                        corroborated_true_missing=int(((second[n:] > 0) & missed).sum()))
    decoder = MSGPTDecoder("cuda", STUDENT)
    decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=8, prefix_attention=True)
    report = dict(molecules=len(test), validation_molecules=n, coverage=coverage,
                  simple_calibration=selected, trained_agreement=agreement, results={})
    for name, bits in (("expanded_simple", simple), ("expanded_trained", trained_bits)):
        report["results"][name] = {**matched_structure(decoder, test, bits, name, output),
                                   "fingerprint": bit_counts(bits, target)}
        write_json(output / "summary.json", report)
        print(f"{name}: {report['results'][name]}", flush=True)


if __name__ == "__main__":
    main()

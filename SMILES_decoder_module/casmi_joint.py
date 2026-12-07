"""Adapt the MS-GPT soft fingerprint pathway with mined same-formula negatives."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
from rdkit import rdBase
import torch
from torch import nn
from torch.nn import functional as F

from spectrum_encoder_module.casmi_fragment_mist import CACHE, LOCAL_MIST, MoleculeFormulaRanker, Spectra
from spectrum_encoder_module.casmi_library_benchmark import ARTIFACTS
from spectrum_encoder_module.casmi_scoring import connectivity_key
from spectrum_encoder_module.finetune_data import write_json
from spectrum_encoder_module.finetune_mist import atomic_save
from spectrum_encoder_module.wide_native_lock import run_lock
from .cached_generation import encode_soft_condition
from .casmi_adaptation import DEVICE, SEED, compare_scores, encode_examples, generate_scores, make_tokens, source_examples
from .distill import decoder_forward
from .distill_data import init_worker
from .fingerprint import FP_BITS, MORGAN, achiral_molecule
from .generate import MSGPTDecoder, supports_formula


BINARY_THRESHOLD = 0.062255859375


class SpectrumFingerprintHead(nn.Module):
    """Train a MIST fingerprint residual on frozen spectrum representations."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.GELU(), nn.Linear(96, FP_BITS))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, baseline, summary):
        return (baseline.clamp(1e-6, 1 - 1e-6).logit() + self.layers(summary)).sigmoid()


@torch.no_grad()
def encode_spectra(backbone, batches):
    probabilities, summaries = [], []
    for inputs in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fingerprint, evidence = backbone(inputs)
        probabilities.append(fingerprint.float().cpu())
        summaries.append(evidence["summary"].float().cpu())
    return torch.cat(probabilities).to(DEVICE), torch.cat(summaries).to(DEVICE)


def open_encoder(run):
    return MoleculeFormulaRanker(run / "selected.ckpt", LOCAL_MIST / "selected.ckpt", CACHE / "data.json", DEVICE)


def prepared_split(encoder, data, split, size):
    rng = np.random.default_rng(SEED + (split == "validation"))
    spectra = Spectra(data / split, encoder.adducts)
    examples = encode_examples(source_examples(spectra, min(len(spectra), size * 3), rng), size, rng,
                              require_negative=False)
    if len(examples) != size:
        raise ValueError(f"Only {len(examples)} of {size} {split} examples were usable")
    def inputs():
        for start in range(0, len(examples), 32):
            positions = np.array([row[0] for row in examples[start:start + 32]])
            yield spectra.batch(positions, DEVICE)["inputs"]
    return examples, encode_spectra(encoder.model.backbone, inputs())


def prepare_inferred(encoder, path, limit):
    truth = json.loads((path / "truth.json").read_text(encoding="utf-8"))
    truth = dict(list(truth.items())[:limit]) if limit is not None else truth
    manifest = json.loads((path / "released" / "formula_hypotheses.json").read_text(encoding="utf-8"))
    rows = [row for row in pq.read_table(path / "queries.parquet").to_pylist() if row["molecule_id"] in truth]
    ids = []

    def batches():
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            positions, inputs = encoder.spectrum_inputs(batch)
            if inputs is not None:
                ids.extend(batch[index]["molecule_id"] for index in positions)
                yield inputs

    raw, summaries = encode_spectra(encoder.model.backbone, batches())
    grouped = defaultdict(list)
    for i, molecule in enumerate(ids):
        grouped[molecule].append(i)
    if set(grouped) != set(truth):
        raise ValueError("Inferred-formula validation requires usable spectra for every molecule")
    formulas = {key: [item["formula"] for item in value["formula_candidates"][:3]
                      if supports_formula(item["formula"])] for key, value in manifest["molecules"].items()}
    return truth, formulas, grouped, (raw, summaries)


@torch.no_grad()
def mine_decoys(decoder, examples, probabilities, draws, batch_size):
    targets = np.unpackbits(np.stack([row[3][1] for row in examples]), axis=1).astype(bool)
    negatives = np.zeros_like(targets)
    has_negative = np.zeros(len(examples), dtype=bool)
    with rdBase.BlockLogs():
        for start in range(0, len(examples), batch_size):
            torch.manual_seed(SEED + start)
            batch = examples[start:start + batch_size]
            formulas = [row[2] for row in batch]
            sampled = decoder.generate_batch(probabilities[start:start + len(batch)] > BINARY_THRESHOLD, formulas, draws)
            for i, (row, candidates) in enumerate(zip(batch, sampled, strict=True), start):
                target = targets[i]
                best_score = -1.0
                for candidate in candidates:
                    if candidate["formula"] != row[2] or connectivity_key(candidate["smiles"]) in (None, row[1]):
                        continue
                    try:
                        bits = MORGAN.GetFingerprintAsNumPy(achiral_molecule(candidate["smiles"])).astype(bool)
                    except (ValueError, RuntimeError):
                        continue
                    if np.array_equal(bits, target):
                        continue
                    similarity = np.count_nonzero(bits & target) / np.count_nonzero(bits | target)
                    if similarity > best_score:
                        negatives[i], has_negative[i], best_score = bits, True, similarity
            if (start // batch_size) % 30 == 0:
                print(f"Mined decoder candidates for {start + len(batch)}/{len(examples)} training molecules", flush=True)
    return tuple(torch.as_tensor(value, device=DEVICE) for value in (targets, negatives, has_negative))


def isomer_loss(probability, target, decoy, mask):
    logits = probability.clamp(1e-6, 1 - 1e-6).logit()
    different = target != decoy
    direction = target.float() - decoy.float()
    margin = (logits * direction).sum(dim=1) / different.sum(dim=1).clamp_min(1)
    return (F.softplus(0.5 - margin) * mask).sum() / mask.sum().clamp_min(1)


def train_step(model, head, features, cases, labels):
    probability = head(*features)
    target, decoy, eligible = labels
    formula_vectors = torch.as_tensor(np.stack([row[3][2] for row in cases]), device=DEVICE)
    tokens, targets, _ = make_tokens([row[3][0] for row in cases])
    context, mask = encode_soft_condition(model, probability, formula_vectors)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = decoder_forward(model, tokens, context, mask)
    token = F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1))
    intersection = (probability * target).sum(dim=1)
    fingerprint = (1 - intersection / (probability.sum(1) + target.sum(1) - intersection).clamp_min(1e-6)).mean()
    isomer = isomer_loss(probability, target, decoy, eligible)
    return token + 0.5 * fingerprint + 0.35 * isomer, (token.detach(), fingerprint.detach(), isomer.detach())


def enable_generation(decoder, batch_size):
    decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=batch_size,
                                     prefix_attention=True, cast_graph_weights=False)


def reset_generation(decoder):
    decoder.generate_tokens = decoder.model.generate
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate(decoder, examples, probabilities, samples, batch_size):
    enable_generation(decoder, batch_size)
    with rdBase.BlockLogs():
        result = generate_scores(decoder, examples, probabilities, samples, batch_size)
    reset_generation(decoder)
    return result


@torch.no_grad()
def evaluate_inferred(decoder, cohort, probabilities, draws, batch_size):
    truth, formulas, grouped, _ = cohort
    ids = list(truth)
    if decoder.soft_fingerprints:
        fingerprints = {key: probabilities[grouped[key]].mean(dim=0) for key in ids}
    else:
        fingerprints = {key: (probabilities[grouped[key]].mean(dim=0) > BINARY_THRESHOLD) for key in ids}
    queries = [(key, formula) for key in ids for formula in formulas[key]]
    candidates = defaultdict(dict)
    enable_generation(decoder, batch_size)
    with rdBase.BlockLogs():
        for start in range(0, len(queries), batch_size):
            torch.manual_seed(SEED + start)
            batch = queries[start:start + batch_size]
            sampled = decoder.generate_batch(torch.stack([fingerprints[key] for key, _ in batch]),
                                             [formula for _, formula in batch], draws)
            for (key, formula), results in zip(batch, sampled, strict=True):
                for result in results:
                    if result["formula"] != formula:
                        continue
                    identity = connectivity_key(result["smiles"])
                    if identity:
                        evidence = (result["count"], -formulas[key].index(formula))
                        candidates[key][identity] = max(candidates[key].get(identity, evidence), evidence)
    reset_generation(decoder)
    ranks = []
    for key in ids:
        order = sorted(candidates[key], key=lambda name: (*(-x for x in candidates[key][name]), name))[:25]
        correct = truth[key]["label"]
        ranks.append(order.index(correct) + 1 if correct in order else None)
    return {"mrr_at_25": sum(1 / rank for rank in ranks if rank) / len(ranks), "top1": ranks.count(1),
            "exact_generated": sum(rank is not None for rank in ranks), "examples": len(ranks),
            "draws": len(queries) * draws, "ranks": ranks}


def show(label, result):
    print(label, {key: val for key, val in result.items() if key != "ranks"}, flush=True)


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    init_worker()
    encoder = open_encoder(args.fragment_run)
    train, train_features = prepared_split(encoder, args.fragment_run / "data", "train", args.train_examples)
    print(f"Prepared {len(train)} training examples", flush=True)
    validation, val_features = prepared_split(encoder, args.fragment_run / "data", "validation", args.validation_examples)
    inferred = prepare_inferred(encoder, args.inferred, args.inferred_limit)
    del encoder
    torch.cuda.empty_cache()
    decoder = MSGPTDecoder("cuda", checkpoint=args.checkpoint)
    decoder.model.requires_grad_(False)
    enable_generation(decoder, args.eval_batch)
    labels = mine_decoys(decoder, train, train_features[0], args.draws, args.eval_batch)
    reset_generation(decoder)
    hard_indices = labels[2].nonzero().flatten().cpu().numpy()
    if not len(hard_indices):
        raise ValueError("No same-formula wrong connectivity was mined")
    print(f"Mined usable same-formula negatives for {len(hard_indices)}/{len(train)} training molecules", flush=True)
    baseline = evaluate(decoder, validation, val_features[0] > BINARY_THRESHOLD, args.draws, args.eval_batch)
    inferred_baseline = evaluate_inferred(decoder, inferred, inferred[3][0], args.draws, args.eval_batch)
    show("baseline validation", baseline)
    show("baseline inferred", inferred_baseline)
    decoder.soft_fingerprints = True
    model = decoder.model
    model.fp_encoder.value_proj.requires_grad_(True)
    for layer in model.cross_attn_layers.values():
        layer.cross_attn.out_proj.requires_grad_(True)
    head = SpectrumFingerprintHead(train_features[1].shape[1]).to(DEVICE)
    decoder_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([{"params": decoder_params, "lr": 3e-5},
                                    {"params": head.parameters(), "lr": 3e-4}], fused=True)
    parameters = decoder_params + list(head.parameters())
    report = {"draws_per_prompt": args.draws, "training_examples": len(train), "mined_examples": len(hard_indices),
              "baseline_validation": baseline, "baseline_inferred": inferred_baseline, "validation": []}
    best = (-1, -1.0)
    rng = np.random.default_rng(SEED)
    step = 0

    def save_validation(active_seconds):
        nonlocal best
        with torch.no_grad():
            validation_result = evaluate(decoder, validation, head(*val_features), args.draws, args.eval_batch)
        key = (validation_result["exact_generated"], validation_result["mrr"])
        report["validation"].append({"step": step, "active_seconds": active_seconds, **validation_result})
        if key > best:
            best = key
            report["selected_step"] = step
            atomic_save({"architecture": "ms_gpt_soft_fingerprint", "model": model.state_dict()},
                        args.output / "selected_decoder.pt")
            atomic_save(head.state_dict(), args.output / "selected_mist_head.pt")
        write_json(args.output / "scores.json", report)
        show(f"validation step {step}", validation_result)

    def finish_evaluation(hour):
        saved = torch.load(args.output / "selected_decoder.pt", map_location="cpu", mmap=True, weights_only=True)
        live = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()
                if parameter.requires_grad}
        live_head = {name: tensor.detach().cpu().clone() for name, tensor in head.state_dict().items()}
        model.load_state_dict({name: saved["model"][name] for name in live}, strict=False)
        head.load_state_dict(torch.load(args.output / "selected_mist_head.pt", map_location="cpu", weights_only=True))
        with torch.no_grad():
            new = evaluate_inferred(decoder, inferred, head(*inferred[3]), args.draws, args.eval_batch)
        new["versus_baseline"] = compare_scores(new, inferred_baseline)
        report[f"hour_{hour}_inferred"] = new
        model.load_state_dict(live, strict=False)
        head.load_state_dict(live_head)
        write_json(args.output / "scores.json", report)
        show(f"hour {hour} inferred", new)
        return new

    began = monotonic()
    interval = args.minutes * 60 / 4
    next_validate = began + interval
    for hour in range(1, args.max_hours + 1):
        deadline = monotonic() + args.minutes * 60
        while monotonic() < deadline:
            hard = rng.choice(hard_indices, args.batch_size // 2, replace=True)
            ordinary = rng.integers(0, len(train), args.batch_size - len(hard))
            indices = np.concatenate((hard, ordinary))
            optimizer.zero_grad(set_to_none=True)
            loss, terms = train_step(model, head, tuple(x[indices] for x in train_features),
                                     [train[i] for i in indices], tuple(x[indices] for x in labels))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or step % 100 == 0:
                print(f"step {step} | token {float(terms[0]):.4f} | fingerprint {float(terms[1]):.4f} | "
                      f"isomer {float(terms[2]):.4f} | grad {float(norm):.3f}", flush=True)
            if monotonic() >= next_validate and monotonic() + 90 < deadline:
                save_validation(monotonic() - began)
                next_validate += interval
        save_validation(monotonic() - began)
        inferred_result = finish_evaluation(hour)
        if hour == 1 and args.max_hours > 1:
            result = report["validation"]
            later = result[-2:]
            improving = len(result) >= 3 and any(
                item["exact_generated"] > max(previous["exact_generated"] for previous in result[:-2])
                for item in later)
            worthwhile = best[0] > baseline["exact_generated"] and (
                improving or inferred_result["mrr_at_25"] > inferred_baseline["mrr_at_25"])
            report["second_hour"] = "continued" if worthwhile else "no recovery trend supporting another hour"
            write_json(args.output / "scores.json", report)
            print("Second hour:", report["second_hour"], flush=True)
            if not worthwhile:
                break
            next_validate = monotonic() + interval
    report["status"] = "complete"
    write_json(args.output / "scores.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fragment-run", default=ARTIFACTS / "casmi_fragment_mist_full_12h", type=Path)
    parser.add_argument("--checkpoint", default=ARTIFACTS / "casmi_decoder_loss" / "full" / "token_ce.pt", type=Path)
    parser.add_argument("--inferred", default=ARTIFACTS / "casmi_decoder_loss" / "inferred_formula", type=Path)
    parser.add_argument("--train-examples", type=int, default=2048)
    parser.add_argument("--validation-examples", type=int, default=128)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--inferred-limit", type=int, help="Use only the first N inferred-formula cases for a smoke run")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--max-hours", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if min(args.train_examples, args.validation_examples, args.draws, args.minutes, args.batch_size, args.eval_batch) <= 0:
        parser.error("Counts and duration must be positive")
    if args.inferred_limit is not None and args.inferred_limit < 1:
        parser.error("The inferred-formula limit must be positive")
    with run_lock(args.output / "train.lock"):
        if (args.output / "scores.json").exists():
            raise ValueError("Use a fresh output directory for a new run")
        run(args)


if __name__ == "__main__":
    main()

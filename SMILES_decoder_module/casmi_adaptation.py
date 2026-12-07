"""Compare spectrum-conditioned MS-GPT training losses on exact structure recovery."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from spectrum_encoder_module.casmi_formula import format_formula, parse_formula
from spectrum_encoder_module.casmi_fragment_mist import CACHE, LOCAL_MIST, MoleculeFormulaRanker, Spectra
from spectrum_encoder_module.casmi_library_benchmark import ARTIFACTS, DATA
from spectrum_encoder_module.casmi_scoring import connectivity_key
from spectrum_encoder_module.finetune_data import LABEL, _project_rows, write_json
from spectrum_encoder_module.finetune_mist import atomic_save
from spectrum_encoder_module.wide_native_lock import run_lock
from .cached_generation import _encode_compact_condition
from .distill import decoder_forward
from .distill_data import encode_chunk, init_worker
from .fingerprint import FP_BITS
from .generate import MODEL_DIR, MSGPTDecoder, supports_formula


SEED = 825
DEVICE = torch.device("cuda")


def source_examples(spectra, count, rng):
    positions = np.sort(rng.choice(len(spectra), count, replace=False))
    source_rows = spectra.data["source_rows"][positions]
    columns = ["inchikey14", LABEL, "molecular_formula"]
    rows = (row for table in _project_rows(DATA, source_rows, columns) for row in table.to_pylist())
    examples = {}
    for position, row in zip(positions, rows, strict=True):
        counts = parse_formula(row["molecular_formula"])
        if row["inchikey14"] and row[LABEL] and counts:
            examples.setdefault(row["inchikey14"], (position, row[LABEL], format_formula(counts)))
    return list(examples.values())


def encode_examples(examples, size, rng, *, require_negative):
    from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec

    rng.shuffle(examples)
    by_formula = defaultdict(list)
    for row in examples:
        by_formula[row[2]].append(row)
    pairs = []
    encoded = {}
    selected_keys = set()
    for position, smiles, formula in examples:
        key = connectivity_key(smiles)
        if not key or key in selected_keys or not supports_formula(formula) or (require_negative and len(by_formula[formula]) < 2):
            continue
        if smiles not in encoded:
            records = encode_chunk([smiles])
            encoded[smiles] = records[0] if records else None
        positive = encoded[smiles]
        if positive is None or not np.array_equal(positive[2], formula_str_to_vec(formula)):
            continue
        negative = None
        if require_negative:
            # Choose the closest available same-formula structure with different connectivity.
            choices = by_formula[formula]
            if len(choices) > 12:
                choices = [choices[i] for i in rng.choice(len(choices), 12, replace=False)]
            best_similarity = -1.0
            bits = np.unpackbits(positive[1]).astype(bool)
            for _, alternative, _ in choices:
                alternative_key = connectivity_key(alternative)
                if not alternative_key or alternative_key == key:
                    continue
                if alternative not in encoded:
                    records = encode_chunk([alternative])
                    encoded[alternative] = records[0] if records else None
                record = encoded[alternative]
                if record is None or not np.array_equal(positive[2], record[2]):
                    continue
                decoy_bits = np.unpackbits(record[1]).astype(bool)
                similarity = np.count_nonzero(bits & decoy_bits) / max(1, np.count_nonzero(bits | decoy_bits))
                if similarity > best_similarity:
                    negative, best_similarity = record, similarity
            if negative is None:
                continue
        pairs.append((position, key, formula, positive, negative))
        selected_keys.add(key)
        if len(pairs) == size:
            break
    return pairs


@torch.inference_mode()
def predict_fingerprints(model, spectra, pairs, threshold):
    results = []
    for offset in range(0, len(pairs), 16):
        positions = np.array([row[0] for row in pairs[offset:offset + 16]])
        batch = spectra.batch(positions, DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probabilities, _, _, _ = model(batch["inputs"], batch["counts"], batch["features"])
        results.append((probabilities.float() > threshold).cpu().numpy())
    return np.concatenate(results)


@torch.inference_mode()
def export_fingerprints(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    encoder = MoleculeFormulaRanker(args.fragment_run / "selected.ckpt", LOCAL_MIST / "selected.ckpt",
                                   CACHE / "data.json", DEVICE)
    columns = ["precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]
    positions, fingerprints = [], []
    offset = 0
    with pq.ParquetFile(args.encode_data) as source:
        for batch in source.iter_batches(batch_size=16, columns=columns):
            selected, inputs = encoder.spectrum_inputs(batch.to_pylist())
            if selected:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    probability, _ = encoder.model.backbone(inputs)
                fingerprints.append(np.packbits((probability.float() > args.threshold).cpu().numpy(), axis=1))
                positions.extend(offset + i for i in selected)
            offset += batch.num_rows
    if not positions:
        raise ValueError("No valid spectra to encode")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, row_index=np.asarray(positions, dtype=np.int64),
                            fingerprint=np.concatenate(fingerprints), input_readings=offset,
                            fingerprint_bits=FP_BITS, fingerprint_radius=2, threshold=args.threshold)
    temporary.replace(args.output)
    print(f"Exported {len(positions):,}/{offset:,} matching fingerprints to {args.output}", flush=True)


def make_tokens(sequences):
    width = max(map(len, sequences))
    ids = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, sequence in enumerate(sequences):
        ids[i, :len(sequence)] = torch.tensor(sequence)
    lengths = torch.tensor([len(sequence) - 1 for sequence in sequences], device=DEVICE)
    ids = ids.to(DEVICE)
    valid = torch.arange(width - 1, device=DEVICE) < lengths[:, None]
    return ids[:, :-1], ids[:, 1:].masked_fill(~valid, -100), lengths


def minibatch_loss(model, examples, fingerprints, *, contrastive_weight, teacher=None):
    positive = [row[3][0] for row in examples]
    negative = [row[4][0] for row in examples]
    fp = torch.as_tensor(fingerprints, device=DEVICE, dtype=torch.float32)
    formulas = torch.as_tensor(np.stack([row[3][2] for row in examples]), device=DEVICE)
    tokens, targets, lengths = make_tokens(positive + negative)
    with torch.no_grad():
        context, mask = _encode_compact_condition(model, fp, formulas)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = decoder_forward(model, tokens, context.repeat(2, 1, 1), mask.repeat(2, 1))
        if teacher is not None:
            with torch.no_grad():
                teacher_logits, _ = decoder_forward(teacher, tokens[:len(examples)], context, mask)
    nll = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none").sum(1)
    pos, neg = (nll / lengths).chunk(2)
    token = nll[:len(examples)].sum() / lengths[:len(examples)].sum()
    # Higher log likelihood for the experimental spectrum's exact connectivity.
    preference = F.softplus(5 * (pos - neg)).mean() / 5
    anchor = torch.zeros_like(token)
    if teacher is not None:
        valid = targets[:len(examples)] != -100
        student_log_prob = logits[:len(examples)].float().log_softmax(dim=-1)
        teacher_prob = teacher_logits.float().softmax(dim=-1)
        anchor = (F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(-1) * valid).sum() / valid.sum()
    return token + contrastive_weight * preference + 0.5 * anchor, token.detach(), preference.detach(), anchor.detach()


@torch.inference_mode()
def generate_scores(decoder, examples, fingerprints, samples, batch_size):
    ranks, formula_candidates = [], []
    for offset in range(0, len(examples), batch_size):
        torch.manual_seed(SEED + offset)
        batch = examples[offset:offset + batch_size]
        formulas = [item[2] for item in batch]
        sampled = decoder.generate_batch(fingerprints[offset:offset + len(batch)], formulas, samples)
        for item, candidates in zip(batch, sampled, strict=True):
            keys = list(dict.fromkeys(key for candidate in candidates if candidate["formula"] == item[2]
                                      if (key := connectivity_key(candidate["smiles"]))))
            formula_candidates.append(len(keys))
            ranks.append(keys.index(item[1]) + 1 if item[1] in keys else None)
    return {"mrr": sum(1 / rank for rank in ranks if rank) / len(ranks),
            "top1": sum(rank == 1 for rank in ranks), "exact_generated": sum(rank is not None for rank in ranks),
            "with_formula_candidate": sum(count > 0 for count in formula_candidates),
            "mean_formula_candidates": float(np.mean(formula_candidates)), "examples": len(ranks), "ranks": ranks}


def compare_scores(after, before):
    differences = np.asarray([(1 / current if current else 0) - (1 / original if original else 0)
                              for current, original in zip(after["ranks"], before["ranks"], strict=True)])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(differences), size=(5000, len(differences)))
    interval = np.quantile(differences[samples].mean(axis=1), (0.025, 0.975))
    return {"mrr_delta": float(differences.mean()), "paired_bootstrap_95pct": interval.tolist()}


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    init_worker()
    run = args.fragment_run
    encoder = MoleculeFormulaRanker(run / "selected.ckpt", LOCAL_MIST / "selected.ckpt", CACHE / "data.json", DEVICE)
    cohorts = {}
    for split, size in (("train", args.train_examples), ("test", args.test_examples)):
        spectra = Spectra(run / "data" / split, encoder.adducts)
        count = min(len(spectra), max(12000, size * 8) if split == "train" else size * 2)
        examples = encode_examples(source_examples(spectra, count, rng), size, rng, require_negative=split == "train")
        if len(examples) < size:
            raise ValueError(f"Only {len(examples)} of {size} requested {split} examples are usable")
        cohorts[split] = examples, predict_fingerprints(encoder.model, spectra, examples, args.threshold)
        print(f"Prepared {len(examples)} {split} examples", flush=True)
    del encoder, spectra
    torch.cuda.empty_cache()

    train, train_fps = cohorts["train"]
    test, test_fps = cohorts["test"]
    checksums = {}
    for name, checkpoint in (("ms_gpt", args.checkpoint), ("fragment_mist", run / "selected.ckpt")):
        with checkpoint.open("rb") as stream:
            checksums[name] = file_digest(stream, "sha256").hexdigest()
    report = {"steps": args.steps, "samples": args.samples, "fingerprint_threshold": args.threshold,
              "batch_size": args.batch_size, "learning_rate": args.lr, "seed": SEED, "checkpoint_sha256": checksums,
              "training_examples": len(train), "evaluation": "Exact connectivity under the supplied true formula",
              "test_connectivity_keys": [row[1] for row in test]}
    arms = (("released", None), ("token_ce", 0.0), ("token_ce_preference", 0.5), ("token_ce_anchor", 0.0))
    for name, weight in arms:
        torch.manual_seed(SEED)
        decoder = MSGPTDecoder("cuda", checkpoint=args.checkpoint)
        model = decoder.model.requires_grad_(False)
        # Fine-tune the spectrum-conditioned output projections only. Keep pretrained language weights frozen.
        for layer in model.cross_attn_layers.values():
            layer.cross_attn.out_proj.requires_grad_(True)
        if weight is not None:
            parameters = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(parameters, lr=args.lr, fused=True)
            samples = np.random.default_rng(SEED)
            teacher = MSGPTDecoder("cuda", checkpoint=args.checkpoint).model if name == "token_ce_anchor" else None
            for step in range(1, args.steps + 1):
                indices = samples.choice(len(train), args.batch_size, replace=False)
                examples = [train[i] for i in indices]
                optimizer.zero_grad(set_to_none=True)
                loss, token, preference, anchor = minibatch_loss(model, examples, train_fps[indices],
                                                                 contrastive_weight=weight, teacher=teacher)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                if step == 1 or step % 100 == 0 or step == args.steps:
                    print(f"{name} update {step}/{args.steps} token={float(token):.5f} "
                          f"preference={float(preference):.5f} anchor={float(anchor):.5f} grad={float(norm):.5f}",
                          flush=True)
            del optimizer, teacher
            atomic_save(model.state_dict(), args.output / f"{name}.pt")
        model.eval()
        decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=16, prefix_attention=True)
        report[name] = generate_scores(decoder, test, test_fps, args.samples, 16)
        if weight is not None:
            report[name]["versus_released"] = compare_scores(report[name], report["released"])
        if name in ("token_ce_preference", "token_ce_anchor"):
            report[name]["versus_token_ce"] = compare_scores(report[name], report["token_ce"])
        write_json(args.output / "scores.json", report)
        print(name, {key: value for key, value in report[name].items() if key != "ranks"}, flush=True)
        del model, decoder
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--encode-data", type=Path, help="Export matched Fragment MIST fingerprints from this Parquet")
    parser.add_argument("--fragment-run", default=ARTIFACTS / "casmi_fragment_mist_full_12h", type=Path)
    parser.add_argument("--checkpoint", default=MODEL_DIR / "ms_gpt_mlm.pt", type=Path)
    parser.add_argument("--threshold", type=float, default=0.062255859375)
    parser.add_argument("--train-examples", type=int, default=2048)
    parser.add_argument("--test-examples", type=int, default=256)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    if min(args.steps, args.samples, args.train_examples, args.test_examples, args.batch_size) < 1:
        parser.error("Use positive training and evaluation counts")
    if args.train_examples < args.batch_size or not 0 < args.threshold < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use a batch that fits the training cohort and positive calibration and learning rates")
    if args.encode_data:
        export_fingerprints(args)
        return
    with run_lock(args.output / "train.lock"):
        run(args)


if __name__ == "__main__":
    main()

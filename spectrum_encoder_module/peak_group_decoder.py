"""Adapt the factorized MS-GPT student to the selected MIST posterior."""

from collections import Counter
import json
import math
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from SMILES_decoder_module.cached_generation import _encode_compact_condition
from SMILES_decoder_module.distill import batch_tensors, batches, decoder_forward
from SMILES_decoder_module.distill_data import MAX_TOKENS, encode_chunk, init_worker
from SMILES_decoder_module.fingerprint import MORGAN, achiral_molecule
from SMILES_decoder_module.generate import MSGPTDecoder, supports_formula
from .casmi_scoring import connectivity_key
from .finetune_data import LABEL, write_json
from .finetune_mist import atomic_save
from .peak_group_data import ROOT, SEED, rows_at
from .peak_group_mist import calibrate, load_data, load_model, metrics, predict


STUDENT = ROOT.parent / "msgpt_layer_distill/kaggle_results/msgpt_distill/reduce_33/student.pt"


def examples(data, predictions, thresholds, decoder):
    rows = rows_at(data.source, data.indices, [LABEL])
    probabilities, _, formulas, _ = predictions
    ids, lengths, fingerprints, vectors = [], [], [], []
    for row, probability, candidates in zip(rows, probabilities, formulas, strict=True):
        encoded = encode_chunk([row[LABEL]])
        if not encoded:
            continue
        tokens, _, target = encoded[0]
        matching = [formula for formula in candidates if supports_formula(formula)
                    and np.array_equal(decoder.formula_str_to_vec(formula), target)]
        if not matching:
            continue
        ids.append(np.pad(np.array(tokens, dtype=np.uint16), (0, MAX_TOKENS - len(tokens))))
        lengths.append(len(tokens))
        fingerprints.append(np.packbits(probability[None, :] > np.asarray(thresholds)[:, None], axis=1))
        vectors.append(target)
    if not lengths:
        raise RuntimeError("No usable decoder targets pair with predicted formulas")
    return dict(ids=np.stack(ids), length=np.array(lengths), posterior=np.stack(fingerprints), formula=np.stack(vectors))


def loss(model, data, indices, band, device):
    tensors = {**data, "fingerprint": data["posterior"][:, band]}
    tokens, targets, valid, fingerprint, formula = batch_tensors(tensors, indices, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        context, context_mask = _encode_compact_condition(model, fingerprint, formula)
        logits, _ = decoder_forward(model, tokens, context, context_mask)
    return F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1)), valid.sum()


@torch.no_grad()
def validate(model, data, device):
    total, tokens = torch.zeros((), device=device), torch.zeros((), device=device)
    for indices in batches(data, 8):
        value, count = loss(model, data, indices, 1, device)
        total += value * count
        tokens += count
    return float(total / tokens)


def train(output, seconds, smoke):
    data = load_data(output)
    encoder, _ = load_model(output / "mist.pt")
    predictions = {name: predict(encoder, data[name]) for name in ("adapt", "validation")}
    thresholds = calibrate(*predictions["validation"][:2])
    del encoder
    torch.cuda.empty_cache()
    decoder = MSGPTDecoder("cuda", STUDENT)
    init_worker()
    training = examples(data["adapt"], predictions["adapt"], thresholds, decoder)
    validation = examples(data["validation"], predictions["validation"], thresholds, decoder)
    print(f"MS-GPT adaptation {len(training['length']):,} training and {len(validation['length']):,} validation targets", flush=True)
    model = decoder.model.requires_grad_(False)
    for layer in model.cross_attn_layers.values():
        layer.cross_attn.q_proj.requires_grad_(True)
        layer.cross_attn.out_proj.requires_grad_(True)
    model.context_proj.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, fused=True)
    original = torch.load(STUDENT, map_location="cpu", mmap=True, weights_only=True)
    metadata = {key: original[key] for key in ("architecture", "model_config", "ffn_rank")}
    del original
    start = monotonic()
    initial = best = validate(model, validation, "cuda")
    step, epoch, last_loss = 0, 0, None
    next_validation = monotonic() + 600
    while True:
        for indices in batches(training, 4 if smoke else 8, epoch):
            optimizer.zero_grad(set_to_none=True)
            value, _ = loss(model, training, indices, step % 3, "cuda")
            value.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            last_loss = float(value.detach())
            step += 1
            if step == 1:
                print(f"MS-GPT first optimizer update, loss {last_loss:.5f}", flush=True)
            if smoke or monotonic() >= next_validation or monotonic() - start >= seconds:
                validation_loss = validate(model, validation, "cuda")
                if validation_loss <= best or smoke:
                    best = validation_loss
                    atomic_save({**metadata, "model": model.state_dict(), "step": step}, output / "decoder.pt")
                progress = dict(step=step, seconds=monotonic() - start, train_loss=last_loss,
                                initial_validation_nll=initial, validation_nll=validation_loss, best_validation_nll=best)
                print(f"MS-GPT {progress}", flush=True)
                write_json(output / "decoder_progress.json", progress)
                next_validation = monotonic() + 600
                if (smoke and step >= 2) or (not smoke and monotonic() - start >= seconds):
                    if not (output / "decoder.pt").exists():
                        print("Validation favored the original distilled student", flush=True)
                    return
        epoch += 1


def structural_metrics(decoder, data, prediction, thresholds, smoke, output):
    probabilities, _, formulas, _ = prediction
    rows = rows_at(data.source, data.indices, [LABEL])
    references = [connectivity_key(row[LABEL]) for row in rows]
    prompts = [(i, rank, formula, band) for i, hypotheses in enumerate(formulas)
               for rank, formula in enumerate(hypotheses) if supports_formula(formula)
               for band in ((1,) if smoke else (0, 1, 2))]
    active = (probabilities[:, None] > np.asarray(thresholds)[None, :, None]).sum(-1)
    buckets = np.searchsorted([64, 128, 256], active)
    prompts.sort(key=lambda prompt: buckets[prompt[0], prompt[3]])
    counts = [Counter() for _ in rows]
    structures = [{} for _ in rows]
    valid = matched = 0
    draws = 2 if smoke else 4
    for start in range(0, len(prompts), 8):
        group = prompts[start:start + 8]
        fingerprint = np.stack([probabilities[i] > thresholds[band] for i, _, _, band in group])
        decoded = decoder.generate_batch(fingerprint, [formula for _, _, formula, _ in group], draws)
        for (i, rank, formula, _), candidates in zip(group, decoded, strict=True):
            for candidate in candidates:
                valid += candidate["count"]
                if candidate["formula"] != formula:
                    continue
                key = connectivity_key(candidate["smiles"])
                if key is None:
                    continue
                matched += candidate["count"]
                bits = MORGAN.GetFingerprintAsNumPy(achiral_molecule(candidate["smiles"])).astype(bool)
                binary = probabilities[i] > thresholds[1]
                agreement = (bits & binary).sum() / max(1, (bits | binary).sum())
                counts[i][key] += candidate["count"] * (0.3 + agreement) / (1 + 0.3 * rank)
                structures[i][key] = {"smiles": candidate["smiles"], "formula": formula}
        if start and start % 256 == 0:
            print(f"Decoded {start:,}/{len(prompts):,} prompts", flush=True)
    ranks = []
    source_rows = data.source.data["source_rows"][data.indices]
    with output.open("w", encoding="utf-8") as stream:
        for source, reference, candidates, smiles in zip(source_rows, references, counts, structures, strict=True):
            order = sorted(candidates, key=lambda key: (-candidates[key], key))
            rank = order.index(reference) + 1 if reference in candidates else None
            ranks.append(rank if rank is not None else math.inf)
            stream.write(json.dumps({"source_row": int(source), "reference_rank": rank,
                                     "candidates": [smiles[key] for key in order[:25]]}) + "\n")
    return dict(spectra=len(rows), prompts=len(prompts), samples=len(prompts) * draws,
                valid_samples=valid, formula_matching_samples=matched,
                spectra_with_candidates=sum(bool(value) for value in counts),
                mrr=float(np.reciprocal(np.asarray(ranks, dtype=float)).mean()),
                **{f"structure_top_{k}": float(np.mean(np.asarray(ranks) <= k)) for k in (1, 5, 10, 25)})


def evaluate(output, smoke):
    data = load_data(output)
    results = {}
    for name, encoder_path, decoder_path in (
        ("baseline", None, STUDENT),
        ("peak_groups", output / "mist.pt", (output / "decoder.pt") if (output / "decoder.pt").exists() else STUDENT),
    ):
        torch.manual_seed(SEED)
        model, _ = load_model(encoder_path)
        validation = predict(model, data["validation"], with_hints=encoder_path is not None)
        thresholds = calibrate(*validation[:2])
        prediction = predict(model, data["test"], with_hints=encoder_path is not None)
        results[name] = metrics(prediction, thresholds[1])
        if encoder_path is not None:
            no_hints = predict(model, data["test"], with_hints=False)
            results[name]["encoder_without_hints"] = metrics(no_hints, thresholds[1])
        del model
        torch.cuda.empty_cache()
        decoder = MSGPTDecoder("cuda", decoder_path)
        decoder.enable_cached_generation("eager", cuda_graph=True, graph_batch_size=8, prefix_attention=True)
        results[name].update(structural_metrics(decoder, data["test"], prediction, thresholds, smoke,
                                                output / f"{name}_candidates.jsonl"))
        results[name]["decoder_checkpoint"] = str(decoder_path)
        print(f"{name} {results[name]}", flush=True)
        write_json(output / "evaluation.json", results)
        del decoder
        torch.cuda.empty_cache()
    if smoke and not all(item["valid_samples"] for item in results.values()):
        raise RuntimeError("A smoke decoder produced no valid SMILES")

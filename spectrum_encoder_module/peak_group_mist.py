"""Fine-tune compact peak-supervised MIST with local reference evidence."""

import json
from time import monotonic

import numpy as np
import torch
from torch import nn

from .casmi_formula import format_formula
from .casmi_fragment_mist import ELEMENTS, build_model, objective, rank_scores
from .casmi_library_benchmark import CACHE
from .finetune_data import write_json
from .finetune_mist import atomic_save
from .peak_group_data import PRIOR, SEED, sources
from .peak_group_retrieval import HINT_SIZE


class GroupMist(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.groups = nn.Sequential(nn.Linear(4 * HINT_SIZE + 2, 96), nn.GELU(), nn.LayerNorm(96))
        self.fingerprint = nn.Linear(96, 4096, bias=False)
        self.formula = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 1, bias=False))
        for output in (self.fingerprint, self.formula[-1]):
            nn.init.zeros_(output.weight)

    def forward(self, inputs, counts, features, *, fragment_targets=False):
        *spectra, hints = inputs
        fingerprint, scores, atom_counts, motifs = self.base(spectra, counts, features,
                                                            fragment_targets=fragment_targets)
        mz, intensity, padding, _, _ = spectra
        strength = hints[..., -1].sum(-1)
        weights = intensity * strength
        windows = (mz[:, :, None] - mz[:, None, :]).abs() <= 30
        windows = windows & ~padding[:, None, :]
        context_weights = windows * weights[:, None]
        flat_hints = hints.flatten(2)
        grouped = torch.bmm(context_weights, flat_hints) / context_weights.sum(-1, keepdim=True).clamp_min(1e-6)
        group_tokens = self.groups(torch.cat((flat_hints, grouped, mz[..., None] / 1000,
                                               intensity[..., None]), dim=-1))
        embedding = (group_tokens * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-6)
        correction = self.fingerprint(embedding).float()
        fingerprint = (fingerprint.float().clamp(1e-6, 1 - 1e-6).logit() + correction).sigmoid()

        # A neutral fragment or neutral loss must fit inside the candidate composition.
        overflow = (hints[:, None, :, :, :-1] - counts[:, :, None, None]).clamp_min(0).mean(-1)
        affinity = (overflow * hints[:, None, :, :, -1]).sum(2)
        confidence = strength.sum(-1, keepdim=True).expand_as(scores)
        delta = self.formula(torch.cat((affinity, confidence[..., None]), dim=-1)).squeeze(-1)
        scores = scores + delta * confidence.clamp(max=1)
        return fingerprint, scores, atom_counts, motifs


class GroupData:
    def __init__(self, source, path):
        self.source = source
        with np.load(path, allow_pickle=False) as cached:
            self.indices, self.hints = cached["indices"], cached["hints"]

    def __len__(self):
        return len(self.indices)

    def batch(self, positions, fragments=False, with_hints=True):
        batch = self.source.batch(self.indices[positions], "cuda", fragments=fragments)
        width = batch["inputs"][0].shape[1]
        hints = torch.as_tensor(self.hints[positions, :width], dtype=torch.float32, device="cuda")
        batch["inputs"] += (hints if with_hints else torch.zeros_like(hints),)
        return batch


def load_data(output):
    spectra = sources()
    return {name: GroupData(spectra["validation" if name == "adapt" else name], output / f"{name}.npz")
            for name in ("train", "validation", "adapt", "test")}


def load_model(checkpoint=None):
    adducts = json.loads((CACHE / "data.json").read_text())["adducts"]
    base, _ = build_model(adducts)
    seed = torch.load(PRIOR / "selected.ckpt", map_location="cpu", mmap=True, weights_only=True)
    base.load_state_dict(seed["model"])
    threshold = seed["fingerprint_threshold"]
    model = GroupMist(base)
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(payload["model"])
        threshold = payload["thresholds"][1]
    return model.cuda(), threshold


def precision():
    return torch.autocast("cuda", dtype=torch.bfloat16)


@torch.inference_mode()
def predict(model, data, with_hints=True):
    model.eval()
    probabilities, targets, ranks, formulas = [], [], [], []
    for start in range(0, len(data), 16):
        positions = np.arange(start, min(start + 16, len(data)))
        batch = data.batch(positions, with_hints=with_hints)
        with precision():
            fp, scores, _, _ = model(batch["inputs"], batch["counts"], batch["features"])
        scores = rank_scores(scores, batch["mask"])
        order = scores.argsort(descending=True)
        rank = (order == batch["label"][:, None]).long().argmax(1) + 1
        rank = rank.masked_fill(batch["label"] < 0, 10000)
        top = order[:, :3].masked_fill(~batch["mask"].gather(1, order[:, :3]), -1).cpu().numpy()
        counts = data.source.data["counts"][data.indices[positions]]
        formulas.extend([[format_formula(dict(zip(ELEMENTS, map(int, atoms[i]), strict=True)))
                          for i in chosen if i >= 0] for atoms, chosen in zip(counts, top, strict=True)])
        probabilities.append(fp.cpu().numpy())
        targets.append(batch["fingerprint"].cpu().numpy().astype(bool))
        ranks.append(rank.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(targets), formulas, np.concatenate(ranks)


def calibrate(probabilities, targets):
    density = float(targets.mean())
    return [float(np.quantile(probabilities, 1 - density * scale)) for scale in (0.85, 1.0, 1.25)]


def metrics(prediction, threshold):
    probabilities, targets, _, ranks = prediction
    selected = probabilities > threshold
    intersection = (selected & targets).sum(1)
    union = (selected | targets).sum(1).clip(min=1)
    return dict(fingerprint_tanimoto=float((intersection / union).mean()),
                **{f"formula_recall_at_{k}": float((ranks <= k).mean()) for k in (1, 3, 8)})


def train(output, seconds, smoke):
    data = load_data(output)
    model, _ = load_model()
    model.base.backbone.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8e-5, fused=True)
    rng = np.random.default_rng(SEED)
    start = monotonic()
    batch_size = 12 if smoke else 32
    best, best_step, step, next_validation = -1, 0, 0, start
    order = rng.permutation(len(data["train"]))
    cursor = 0
    loss = None
    while True:
        finished = step == 3 if smoke else monotonic() - start >= seconds
        if monotonic() >= next_validation or finished:
            prediction = predict(model, data["validation"])
            thresholds = calibrate(*prediction[:2])
            results = metrics(prediction, thresholds[1])
            score = results["fingerprint_tanimoto"] + 0.5 * results["formula_recall_at_3"]
            if score >= best or (smoke and step == 3):
                best, best_step = score, step
                atomic_save({"model": model.state_dict(), "thresholds": thresholds, "step": step},
                            output / "mist.pt")
            record = dict(step=step, best_step=best_step, seconds=monotonic() - start, last_loss=loss, **results)
            print(f"MIST {record}", flush=True)
            write_json(output / "mist_progress.json", record)
            next_validation = monotonic() + 900
        if finished:
            break
        if cursor + batch_size > len(order):
            order = rng.permutation(len(data["train"]))
            cursor = 0
        batch = data["train"].batch(order[cursor:cursor + batch_size], fragments=True)
        model.train()
        model.base.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        with precision():
            loss_tensor, *_ = objective(model, batch, True)
        loss_tensor.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss = float(loss_tensor.detach())
        step += 1
        if step == 1:
            print(f"MIST first optimizer update, loss {loss:.5f}", flush=True)
        cursor += batch_size
    if not step:
        raise RuntimeError("MIST finished without an optimizer update")

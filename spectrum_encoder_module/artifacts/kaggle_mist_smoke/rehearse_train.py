"""Run wall-clock-bounded MIST compression, regrowth, and continuation on dual T4s."""

import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
from time import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from mist.metrics import soft_tanimoto_distance
from spectrum_encoder_module.encoder_validation import CALIBRATION_THRESHOLDS
from spectrum_encoder_module.native_mist import NATIVE_ARCHITECTURE, NativeSpectrumMist
from spectrum_encoder_module.wide_native_model import objective, optimizer_for


GLOBAL_BATCH = 1024
TARGET = 72_298_020
MIN_STUDENT_READINGS = 98_304


def event(name, **values):
    if dist.get_rank() == 0:
        print(name + ' ' + json.dumps(values), flush=True)
        with (Path('/kaggle/working') / 'mist-cycle-events.jsonl').open('a') as stream:
            stream.write(json.dumps({'event': name, **values}) + '\n')


def model_from(path):
    saved = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    model = NativeSpectrumMist(saved['backbone_config'], saved['residual_width'])
    model.load_state_dict(saved['model'])
    return model, saved['backbone_config'], saved['residual_width']


def blocks(model):
    return list(model.attention_residuals) + list(model.unfolding_residuals)


def student_ranks(teacher, original_ranks, denominator):
    costs = [b[1].in_features + b[3].out_features + 1 for b in blocks(teacher)]
    widths = [*original_ranks['attention'], *original_ranks['unfolding']]
    desired = round(TARGET / denominator)
    ratio = desired / sum(cost * width for cost, width in zip(costs, widths, strict=True))
    removed = [min(width - 1, round(width * ratio)) for width in widths]
    for i, cost in sorted(enumerate(costs), key=lambda pair: pair[1], reverse=True):
        remaining = desired - sum(c * n for c, n in zip(costs, removed, strict=True))
        removed[i] = max(0, min(widths[i] - 1, removed[i] + round(remaining / cost)))
    retained = [width - gone for width, gone in zip(widths, removed, strict=True)]
    split = len(original_ranks['attention'])
    return {'attention': retained[:split], 'unfolding': retained[split:]}


@torch.no_grad()
def resize(old, config, ranks, prune):
    new = NativeSpectrumMist(config, ranks)
    before = old.state_dict()
    after = new.state_dict()
    for key, value in after.items():
        if value.shape == before[key].shape:
            value.copy_(before[key])
    for source, dest in zip(blocks(old), blocks(new), strict=True):
        if prune:
            strength = source[1].weight.norm(dim=1) * source[3].weight.norm(dim=0)
            keep = strength.topk(dest[1].out_features, sorted=False).indices.sort().values
            dest[1].weight.copy_(source[1].weight[keep])
            dest[1].bias.copy_(source[1].bias[keep])
            dest[3].weight.copy_(source[3].weight[:, keep])
        else:
            width = source[1].out_features
            dest[1].weight[:width].copy_(source[1].weight)
            dest[1].bias[:width].copy_(source[1].bias)
            dest[3].weight[:, :width].copy_(source[3].weight)
    return new


def batch(cache, indices, device):
    rows = cache[indices]
    padding = np.arange(rows['mz'].shape[1]) >= rows['length'][:, None]
    mz = torch.as_tensor(rows['mz'].copy(), device=device)
    intensity = torch.as_tensor(rows['intensity'].copy(), device=device).float()
    padding = torch.as_tensor(padding, device=device)
    packed = torch.as_tensor(rows['target'].copy(), device=device)
    shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    fingerprints = ((packed.unsqueeze(-1) >> shifts) & 1).flatten(1).float()
    return (mz, intensity, padding), fingerprints


@torch.inference_mode()
def validation(model, rows, device):
    model.eval()
    totals = torch.zeros(len(CALIBRATION_THRESHOLDS), dtype=torch.float64, device=device)
    for start in range(0, len(rows), 128):
        x, y = batch(rows, np.arange(start, min(len(rows), start + 128)), device)
        probs, _ = model(x)
        positive = y.bool()
        for i, threshold in enumerate(CALIBRATION_THRESHOLDS):
            pred = probs >= threshold
            intersection = (pred & positive).sum(dim=1)
            union = (pred | positive).sum(dim=1)
            totals[i] += (intersection.double() / union.clamp_min(1)).sum()
    scores = (totals / len(rows)).tolist()
    index = max(range(len(scores)), key=scores.__getitem__)
    return {'tanimoto': scores[index], 'threshold': CALIBRATION_THRESHOLDS[index], 'spectra': len(rows)}


def shared_score(model, rows, device):
    score = [validation(model.to(device), rows, device) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(score, src=0, device=device)
    return score[0]


def save(path, model, config, ranks, result):
    temporary = path.with_suffix('.tmp')
    torch.save({'architecture': NATIVE_ARCHITECTURE, 'backbone_config': config, 'residual_width': ranks,
                'model': model.state_dict(), 'selection': {'validation': result}}, temporary)
    temporary.replace(path)


def training(model, rows, deadline, device, seed, phase, teacher=None, *, global_batch=GLOBAL_BATCH,
             accumulation=1, duration=None, loss_name='composite', checkpoint=None):
    rank = dist.get_rank()
    world = dist.get_world_size()
    if global_batch % (world * accumulation) or len(rows) < global_batch:
        raise ValueError('Each worker must receive equal microbatches from a full global batch')
    if teacher is not None:
        teacher.to(device).eval()
    model.to(device).train()
    ddp = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
                                  gradient_as_bucket_view=True)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999)) if rank == 0 else None
    optimizer = optimizer_for(model, device)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    order = np.random.default_rng(seed)
    local = global_batch // world
    microbatch = local // accumulation
    step = skipped = attempted = 0
    minimum = min(len(rows) // global_batch * global_batch, MIN_STUDENT_READINGS)
    start = time()
    end = start + duration if duration is not None else deadline - (75 if teacher is not None else 150)
    next_checkpoint = start + 3600 if checkpoint is not None else float('inf')
    last_log = start - 300
    event('MIST_PHASE_START', phase=phase, global_batch=global_batch, per_rank_batch=local,
          microbatch=microbatch, accumulation=accumulation, world_size=world, loss_name=loss_name)
    while True:
        indices = order.permutation(len(rows))
        for offset in range(0, len(indices) - global_batch + 1, global_batch):
            if attempted % 8 == 0:
                now = time()
                action = torch.tensor(0 if now >= end else 2 if step and now >= next_checkpoint else 1,
                                      device=device)
                dist.broadcast(action, src=0)
                action = int(action)
                if action == 0:
                    break
                if action == 2:
                    checkpoint(ema.module if ema is not None else model, step)
                    next_checkpoint += 3600
            progress = min(1., max(0., (time() - start) / max(1., end - start)))
            factor = min(1., (attempted + 10) / 100) * (1. - 0.75 * progress)
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr'] * factor
            optimizer.zero_grad(set_to_none=True)
            loss_value = torch.zeros((), device=device)
            for piece in range(accumulation):
                first = offset + rank * local + piece * microbatch
                x, y = batch(rows, indices[first:first + microbatch], device)
                if teacher is not None:
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                        soft, teacher_outputs = teacher(x)
                    summaries = teacher_outputs['summary'].float()
                    soft = soft.float()
                else:
                    soft, summaries = y[:0], None
                with (ddp.no_sync() if piece + 1 < accumulation else nullcontext()):
                    with torch.autocast('cuda', dtype=torch.float16):
                        prediction, outputs = ddp(x)
                    if loss_name == 'soft-tanimoto':
                        loss = soft_tanimoto_distance(prediction.float(), y).mean()
                    else:
                        loss = objective(prediction, outputs, y, soft, summaries, 4.0)
                    loss = loss / accumulation
                    scaler.scale(loss).backward()
                loss_value += loss.detach()
                del prediction, outputs, loss
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
            valid = (torch.isfinite(loss_value) & torch.isfinite(norm) & (norm <= 128)).to(torch.int32)
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if bool(valid):
                torch.nn.utils.clip_grads_with_norm_(model.parameters(), 5, norm)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update_parameters(model)
                step += 1
            else:
                scaler.update(new_scale=max(1., scaler.get_scale() / 2))
                skipped += 1
            attempted += 1
            if rank == 0 and time() - last_log >= 300:
                event('MIST_PHASE_PROGRESS', phase=phase, updates=step, skipped=skipped, loss=float(loss_value),
                      spectra_per_second=round(attempted * global_batch / max(1., time() - start), 1))
                last_log = time()
        else:
            continue
        break
    event('MIST_PHASE_END', phase=phase, updates=step, skipped=skipped, spectra=step * global_batch,
          elapsed=round(time() - start, 1), minimum_student_spectra=minimum)
    if not step or skipped > max(10, attempted // 10):
        raise RuntimeError(f'{phase} unstable or empty: {step} updates, {skipped} skipped')
    if teacher is not None:
        teacher.cpu()
    trained = ema.module if ema is not None else model
    del ddp, optimizer, ema
    gc.collect()
    torch.cuda.empty_cache()
    return trained, step * global_batch >= minimum


def sync_weights(model):
    for parameter in model.state_dict().values():
        dist.broadcast(parameter, src=0)


def continuation(model, config, ranks, rows, holdout, baseline, device, duration, loss_name):
    global_batch = 2 * GLOBAL_BATCH
    output = Path('/kaggle/working')
    best = baseline

    def evaluate(candidate, step):
        nonlocal best
        result = shared_score(candidate, holdout, device)
        if result['tanimoto'] > best['tanimoto']:
            if dist.get_rank() == 0:
                save(output / 'selected.ckpt', candidate, config, ranks, result)
            best = result
        event('MIST_CONTINUATION_VALIDATION', updates=step, best_tanimoto=best['tanimoto'], **result)
        return result

    finished, _ = training(model, rows, None, device, 824, 'continuation',
                           global_batch=global_batch, accumulation=2, duration=duration,
                           loss_name=loss_name, checkpoint=evaluate)
    result = evaluate(finished, 'final')
    if dist.get_rank() == 0:
        save(output / 'continued.ckpt', finished, config, ranks, result)
    event('MIST_CONTINUATION_COMPLETE', baseline=baseline, final=result, best=best,
          improved=best['tanimoto'] > baseline['tanimoto'], batch=global_batch, loss_name=loss_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--rehearsal-start', type=float)
    parser.add_argument('--rehearsal-seconds', type=int, default=3600)
    parser.add_argument('--rehearsal-distill-seconds', type=int, default=900)
    parser.add_argument('--continuation-seconds', type=int)
    parser.add_argument('--loss', choices=('composite', 'soft-tanimoto'), default='composite')
    args = parser.parse_args()
    if args.continuation_seconds is not None and args.continuation_seconds < 1:
        parser.error('--continuation-seconds must be positive')
    torch.set_num_threads(2)
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    torch.manual_seed(421)
    rows = np.load('train.npy', mmap_mode='r', allow_pickle=False)
    holdout = np.load('validation.npy', mmap_mode='r', allow_pickle=False)
    event('MIST_RUN_START', training=len(rows), validation=len(holdout),
          batch=2 * GLOBAL_BATCH if args.continuation_seconds else GLOBAL_BATCH,
          devices=[torch.cuda.get_device_name(i) for i in range(2)])
    teacher, config, full_ranks = model_from(args.checkpoint)
    baseline = shared_score(teacher, holdout, device)
    event('MIST_INITIAL_VALIDATION', **baseline)
    if args.continuation_seconds:
        if abs(baseline['tanimoto'] - 0.37322526) > 0.003:
            raise RuntimeError('Recursive checkpoint validation failed to reproduce the expected score')
        if rank == 0:
            save(Path('/kaggle/working/selected.ckpt'), teacher, config, full_ranks, baseline)
        continuation(teacher, config, full_ranks, rows, holdout, baseline, device, args.continuation_seconds, args.loss)
        dist.destroy_process_group()
        return
    if abs(baseline['tanimoto'] - 0.37169284) > 0.006:
        raise RuntimeError('Parent validation failed to reproduce the expected score')
    teacher.cpu()
    rehearsal = args.rehearsal_start is not None
    clock = [args.rehearsal_start if rehearsal else time()]
    dist.broadcast_object_list(clock, src=0, device=device)
    start = clock[0]
    full_time, distill_time, cycles = ((args.rehearsal_seconds, args.rehearsal_distill_seconds, 1)
                                     if rehearsal else (9000, 1800, 4))
    denominator = 3
    best_path = Path('/kaggle/working/selected.ckpt')
    if rank == 0:
        save(best_path, teacher, config, full_ranks, baseline)
    for cycle in range(cycles):
        parent_score = baseline['tanimoto']
        ranks = student_ranks(teacher, full_ranks, denominator)
        compact = resize(teacher, config, ranks, prune=True)
        count = compact.parameter_breakdown()['stored_learned_scalars']
        event('MIST_DISTILL_START', cycle=cycle + 1, denominator=denominator, student_parameters=count,
              parent_score=parent_score, minimum_score=0.95 * parent_score)
        student, enough = training(compact, rows, start + cycle * full_time + distill_time, device,
                                   61 + cycle, 'distill', teacher)
        score = shared_score(student, holdout, device)
        accepted = enough and score['tanimoto'] >= 0.95 * parent_score
        event('MIST_DISTILL_DECISION', cycle=cycle + 1, accepted=accepted, enough_training=enough,
              ratio=score['tanimoto'] / parent_score, **score)
        if accepted or rehearsal:
            sync_weights(student)
            student.cpu()
            regrown = resize(student, config, full_ranks, prune=False)
            assert regrown.parameter_breakdown()['stored_learned_scalars'] == TARGET
            if rank == 0:
                x, _ = batch(holdout, np.arange(16), device)
                student.to(device).eval()
                regrown.to(device).eval()
                with torch.inference_mode():
                    p = student(x)[0]
                    q = regrown(x)[0]
                    delta = float((p - q).abs().max())
                event('MIST_REGROW_PARITY', cycle=cycle + 1, max_abs_delta=delta)
                if delta > 2e-5:
                    raise RuntimeError('Zero-output regrowth changed the student predictions')
                student.cpu()
            if not accepted:
                del regrown
        if accepted:
            candidate = regrown
        else:
            denominator += 1
            candidate = teacher
            # Keep the original checkpoint on disk in case continuation regresses.
        del compact, student
        gc.collect()
        torch.cuda.empty_cache()
        developed, _ = training(candidate, rows, start + (cycle + 1) * full_time, device,
                                819 + cycle, 'expanded' if accepted else 'teacher_continuation')
        report = shared_score(developed, holdout, device)
        improved = report['tanimoto'] >= parent_score
        event('MIST_CYCLE_DECISION', cycle=cycle + 1, advanced=improved, student_accepted=accepted,
              next_denominator=denominator, **report)
        if improved and rank == 0:
            save(best_path, developed, config, full_ranks, report)
        del developed, candidate
        if accepted:
            del regrown
        del teacher
        dist.barrier(device_ids=[device.index])
        teacher, _, _ = model_from(best_path)
        resume_score = shared_score(teacher, holdout, device)
        if abs(resume_score['tanimoto'] - (report if improved else baseline)['tanimoto']) > 2e-6:
            raise RuntimeError('Reloaded checkpoint did not reproduce its selected score')
        event('MIST_CHECKPOINT_RELOAD', cycle=cycle + 1, **resume_score)
        baseline = resume_score
        teacher.cpu()
        gc.collect()
        torch.cuda.empty_cache()
    event('MIST_RUN_COMPLETE', rehearsal=rehearsal, elapsed_seconds=round(time() - start, 1), **baseline)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

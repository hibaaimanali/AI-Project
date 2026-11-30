"""Exercise the wide MIST training path on one or two Kaggle T4s."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from spectrum_encoder_module.native_mist import NativeSpectrumMist
from spectrum_encoder_module.shared_linear import SharedLinear
from spectrum_encoder_module.wide_native_model import objective, optimizer_for


WARMUP = 10
MEASURE = 30


def fixture(batch, rank):
    rng = np.random.default_rng(121 + rank)
    shape = (WARMUP + MEASURE, batch, 48)
    lengths = rng.integers(8, 49, size=shape[:2])
    padding = np.arange(48)[None, None, :] >= lengths[..., None]
    mz = rng.uniform(40, 850, size=shape).astype(np.float32)
    intensity = rng.random(shape, dtype=np.float32)
    mz[padding] = 0
    intensity[padding] = 0
    targets = np.packbits(rng.random((*shape[:2], 4096), dtype=np.float32) < 0.011, axis=-1)
    soft = (rng.random((shape[0], batch // 8, 4096), dtype=np.float32) ** 5).astype(np.float16)
    summary = rng.standard_normal((shape[0], batch // 8, 1024)).astype(np.float16)
    return mz, intensity, padding, targets, soft, summary


class Prefetch:
    def __init__(self, arrays, device):
        self.arrays = arrays
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device)
        self.slots = [[torch.empty_like(torch.from_numpy(array[0]), pin_memory=True) for array in arrays]
                      for _ in range(2)]
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.used = [False, False]
        self.shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
        self.pending = self.enqueue(0)

    def enqueue(self, index):
        slot = index % 2
        if self.used[slot]:
            self.ready[slot].synchronize()
        for host, array in zip(self.slots[slot], self.arrays, strict=True):
            host.copy_(torch.from_numpy(array[index]))
        with torch.cuda.stream(self.copy_stream):
            batch = [host.to(self.device, non_blocking=True) for host in self.slots[slot]]
            self.ready[slot].record(self.copy_stream)
        self.used[slot] = True
        return batch

    def get(self, index):
        batch = self.pending
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.ready[index % 2])
        for value in batch:
            value.record_stream(stream)
        if index + 1 < len(self.arrays[0]):
            self.pending = self.enqueue(index + 1)
        mz, intensity, padding, packed, soft, summary = batch
        target = ((packed.unsqueeze(-1) >> self.shifts) & 1).flatten(1).float()
        return (mz, intensity, padding), target, soft.float(), summary.float()


def inline_batch(arrays, index, device):
    mz, intensity, padding, packed, soft, summary = (array[index] for array in arrays)
    inputs = tuple(torch.as_tensor(value, device=device) for value in (mz, intensity, padding))
    target = np.unpackbits(packed, axis=1).astype(np.float32)
    labels = tuple(torch.as_tensor(value, dtype=torch.float32, device=device) for value in (target, soft, summary))
    return inputs, *labels


def benchmark(label, batch, rank, world, device, broadcast, prefetch):
    torch.manual_seed(219)
    config = json.loads(Path('model_config.json').read_text())
    module = NativeSpectrumMist(config['backbone'], config['ranks'])
    count = module.parameter_breakdown()['stored_learned_scalars']
    assert count == 72_298_020, count
    buffer_bytes = sum(buf.numel() * buf.element_size() for buf in module.buffers())
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer, SharedLinear):
                layer.assignments.random_(layer.codebook.shape[1])
                torch.nn.init.uniform_(layer.codebook, -layer.in_features ** -0.5, layer.in_features ** -0.5)
                if layer.bias is not None:
                    torch.nn.init.zeros_(layer.bias)
    module.to(device)
    model = DistributedDataParallel(module, device_ids=[device.index], broadcast_buffers=broadcast,
                                    gradient_as_bucket_view=not broadcast) if world == 2 else module
    ema = AveragedModel(module, use_buffers=False, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    optimizer = optimizer_for(module, device)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    arrays = fixture(batch, rank)
    pipeline = Prefetch(arrays, device) if prefetch else None
    if prefetch:
        staged = pipeline.get(0)
        inline = inline_batch(arrays, 0, device)
        for actual, reference in zip((*staged[0], *staged[1:]), (*inline[0], *inline[1:]), strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        pipeline = Prefetch(arrays, device)
    torch.cuda.reset_peak_memory_stats(device)
    skipped = 0
    for index in range(WARMUP + MEASURE):
        if index == WARMUP:
            torch.cuda.synchronize(device)
            if world == 2:
                dist.barrier(device_ids=[device.index])
            started = perf_counter()
        inputs, target, soft, summary = pipeline.get(index) if pipeline else inline_batch(arrays, index, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            prediction, outputs = model(inputs)
        loss = objective(prediction, outputs, target, soft, summary, 1.0)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.get_total_norm([parameter.grad for parameter in module.parameters()
                                               if parameter.grad is not None])
        checks = torch.stack((loss.detach().isfinite(), norm.isfinite(), norm <= 128)).to(dtype=torch.int32)
        if not prefetch:
            bool(loss.detach().isfinite())
            bool(norm.isfinite())
        if world == 2:
            dist.all_reduce(checks, op=dist.ReduceOp.MIN)
        valid = bool(checks.all())
        if valid:
            torch.nn.utils.clip_grads_with_norm_(module.parameters(), 5, norm)
            scaler.step(optimizer)
            scaler.update()
            ema.update_parameters(module)
        else:
            scaler.update(new_scale=scaler.get_scale() / 2)
            skipped += 1
    torch.cuda.synchronize(device)
    timing = torch.tensor([perf_counter() - started, torch.cuda.max_memory_reserved(device) / 2**30], device=device)
    if world == 2:
        dist.all_reduce(timing, op=dist.ReduceOp.MAX)
    elapsed, memory = timing.tolist()
    assert skipped < WARMUP, (label, skipped)
    if world == 2:
        sample = next(module.parameters()).detach().flatten()[:32].clone()
        local = sample.clone()
        dist.broadcast(sample, src=0)
        torch.testing.assert_close(local, sample, rtol=0, atol=0)
    result = {'case': label, 'world_size': world, 'local_batch': batch, 'global_batch': world * batch,
              'spectra_per_second': round(world * batch * MEASURE / elapsed, 1), 'peak_reserved_gib': round(memory, 2),
              'skipped_updates': skipped, 'last_loss': round(float(loss), 6), 'buffer_mib': round(buffer_bytes / 2**20, 2)}
    if rank == 0:
        print('MIST_SMOKE_RESULT ' + json.dumps(result), flush=True)
        with Path('/kaggle/working/mist-smoke-results.jsonl').open('a') as stream:
            stream.write(json.dumps(result) + '\n')


def main():
    rank = int(os.getenv('LOCAL_RANK', '0'))
    world = int(os.getenv('WORLD_SIZE', '1'))
    torch.set_num_threads(1)
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    if world == 2:
        dist.init_process_group('nccl', device_id=device)
    print(f'MIST_DEVICE rank={rank} device={torch.cuda.get_device_name(device)} capability={torch.cuda.get_device_capability(device)}', flush=True)
    if world == 1:
        benchmark('single_gpu_eager', 128, rank, world, device, True, False)
    else:
        requested = os.getenv('MIST_SMOKE_GLOBAL_BATCH')
        if requested is not None:
            batch = int(requested)
            if batch not in (512, 1024, 2048):
                raise ValueError(f'Unexpected global batch {batch}')
            benchmark('ddp_packed_prefetch', batch // world, rank, world, device, False, True)
            dist.destroy_process_group()
            return
        for label, batch, broadcast, prefetch in (
            ('ddp_baseline', 128, True, False),
            ('ddp_buffer_and_bucket_tuning', 128, False, False),
            ('ddp_packed_prefetch', 128, False, True),
            ('ddp_packed_prefetch', 256, False, True),
        ):
            benchmark(label, batch, rank, world, device, broadcast, prefetch)
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

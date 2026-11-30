"""Force an interrupted training process and verify resume and fallback bit-for-bit."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .finetune_data import write_json
from .wide_native_resume import VerifiedResume
from .wide_native_train import BatchStream, schedule


def _worker(output, mode):
    torch.set_num_threads(1)
    torch.manual_seed(25)
    model = nn.Sequential(nn.Linear(3, 6), nn.GELU(), nn.Dropout(0.25), nn.Linear(6, 2))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9))
    optimizer = torch.optim.AdamW(model.parameters())
    stream = BatchStream(11, 3, 42)
    manager = VerifiedResume(output)
    position = 0
    if mode in ("resume", "fallback"):
        restored, name = manager.restore()
        assert name == ("resume.pt" if mode == "resume" else "resume_previous.pt")
        position = restored["steps"]
        assert restored["sampler"]["primary"] == stream.cursor(position)
        assert restored["schedule"] == schedule(position, restored["active_seconds"], 10, stream.cursor(position)[0])
        model.load_state_dict(restored["model"])
        ema.load_state_dict(restored["ema"])
        optimizer.load_state_dict(restored["optimizer"])
        torch.set_rng_state(restored["cpu_rng"])
        del restored
    rows = torch.arange(33, dtype=torch.float32).reshape(-1, 3).div(33)
    for index in range(position, 6):
        optimizer.param_groups[0]["lr"] = 0.02 * schedule(index, index * 0.25, 10, stream.cursor(index)[0])["learning_rate_multiplier"]
        optimizer.zero_grad(set_to_none=True)
        prediction = model(rows[stream.indices(index)])
        prediction.square().mean().backward()
        optimizer.step()
        ema.update_parameters(model)
        step = index + 1
        if (mode == "interrupt" and step == 3) or (mode == "resume" and step in (4, 6)):
            manager.save({"settings": {"smoke": True}, "steps": step, "active_seconds": step * 0.25,
                          "model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                          "schedule": schedule(step, step * 0.25, 10, stream.cursor(step)[0]),
                          "sampler": {"primary": stream.cursor(step)}, "cpu_rng": torch.get_rng_state(), "gpu_rng": None})
            if mode == "interrupt":
                os._exit(17)
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state()}, output / f"result_{mode}.pt")


def _identical(first, second):
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_identical(value, second[key]) for key, value in first.items())
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(_identical(left, right) for left, right in zip(first, second, strict=True))
    if isinstance(first, torch.Tensor):
        return torch.equal(first, second)
    return first == second


def smoke(output):
    with TemporaryDirectory(dir=output) as directory:
        root = Path(directory)
        for phase in ("reference", "interrupt", "resume", "fallback"):
            if phase == "fallback":
                (root / "resume.pt").write_bytes(b"deliberately corrupted disposable snapshot")
            result = subprocess.run([sys.executable, "-X", "utf8", "-m", "spectrum_encoder_module.wide_native_resume_smoke",
                                     "--output", str(root), "--worker", phase], check=False, timeout=45)
            if result.returncode != (17 if phase == "interrupt" else 0):
                raise RuntimeError(f"The disposable {phase} worker returned {result.returncode}")
        reference = torch.load(root / "result_reference.pt", map_location="cpu", weights_only=True)
        for phase in ("resume", "fallback"):
            result = torch.load(root / f"result_{phase}.pt", map_location="cpu", weights_only=True)
            if not _identical(reference, result):
                raise RuntimeError(f"The disposable {phase} run disagrees with uninterrupted training")
    write_json(output / "resume_smoke.json", {"passed": True, "exit_code": 17, "interrupt_after_step": 3,
                                              "fallback_checkpoint_step": 4, "final_step": 6,
                                              "identical_model_optimizer_ema_and_rng": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        _worker(args.output, args.worker)
    else:
        smoke(args.output)


if __name__ == "__main__":
    main()

"""Durable paired-file checkpoint rotation for active-budget training."""

import os
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile, ZipFile

import torch


class VerifiedResume:
    def __init__(self, directory):
        self.current = Path(directory) / "resume.pt"
        self.previous = self.current.with_name("resume_previous.pt")
        self.current_verified = False

    @staticmethod
    def _load(path):
        with ZipFile(path) as archive:
            damaged = archive.testzip()
        if damaged is not None:
            raise RuntimeError(f"Checkpoint record failed CRC verification: {damaged}")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        expected = {"settings", "steps", "active_seconds", "model", "optimizer", "ema", "schedule", "sampler",
                    "cpu_rng", "gpu_rng"}
        if not expected <= set(payload):
            raise RuntimeError("Resume checkpoint is missing state")
        return payload

    def restore(self):
        for candidate in (self.current, self.previous):
            if candidate.exists():
                try:
                    value = self._load(candidate)
                except (BadZipFile, OSError, RuntimeError, EOFError, UnpicklingError) as error:
                    print(f"Cannot load {candidate.name}: {error}", flush=True)
                    continue
                self.current_verified = candidate == self.current
                return value, candidate.name
        if self.current.exists() or self.previous.exists():
            raise RuntimeError("Both resume snapshots failed verification")
        return None, None

    def save(self, value):
        temporary = self.current.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        checked = self._load(temporary)
        if checked["steps"] != value["steps"] or checked["sampler"] != value["sampler"]:
            raise RuntimeError("Checkpoint verification did not reproduce the saved progress")
        del checked
        if self.current_verified and self.current.exists():
            self.current.replace(self.previous)
        temporary.replace(self.current)
        self.current_verified = True

"""Keep post-three-epoch native checkpoints from the live, uninterrupted run."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import sleep

import torch

from .finetune_data import write_json
from .finetune_mist import atomic_save


MINIMUM_EPOCHS = 3
ELIGIBLE_PAIR = "native_eligible_pair.pt"


def epoch_requirement(train_readings, primary_per_batch):
    required = MINIMUM_EPOCHS * train_readings
    return {"minimum_full_primary_epochs": MINIMUM_EPOCHS, "eligible_training_readings": train_readings,
            "primary_readings_per_update": primary_per_batch, "minimum_primary_exposures_per_arm": required,
            "first_eligible_update_per_arm": (required + primary_per_batch - 1) // primary_per_batch,
            "counting_rule": "Complete each seeded permutation of all primary training rows. Auxiliary teacher draws do not count."}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _validation_history(path):
    if not path.exists():
        return {}
    history = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        history[entry["step"]] = entry
    return history


def capture_eligible_pair(output, rule, destination=ELIGIBLE_PAIR):
    """Copy the best available, validated EMA pair at or after the required primary updates."""
    eligible = output / destination
    first_step = rule["first_eligible_update_per_arm"]
    history = _validation_history(output / "native_validation.jsonl")
    if not any(step >= first_step for step in history):
        return None
    best = None
    if eligible.exists():
        existing = torch.load(eligible, map_location="cpu", weights_only=True, mmap=True)
        best = existing["selection"]
        del existing
        if best["step"] < first_step:
            raise RuntimeError("Existing eligible pair predates the minimum number of epochs")
    expected = max((x["mean_arm_validation_tanimoto"] for step, x in history.items() if step >= first_step),
                   default=-1)
    if best is not None and best["mean_arm_validation_tanimoto"] >= expected:
        return best
    backbone = torch.load(output / "student.ckpt", map_location="cpu", weights_only=True, mmap=True)["config"]["model"]
    sources = ("native_qualified_pair.pt", ELIGIBLE_PAIR, "native_resume_previous.pt", "native_resume.pt", "native_best_pair.pt")
    for filename in sources:
        if filename == destination:
            continue
        source = output / filename
        if not source.exists():
            continue
        snapshot = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        selection = snapshot.get("selection") or history.get(snapshot.get("steps"))
        if selection is None or selection["step"] < first_step or (
                best is not None and selection["mean_arm_validation_tanimoto"] <= best["mean_arm_validation_tanimoto"]):
            del snapshot
            continue
        if "states" in snapshot:
            states = {name: {key: value.clone() for key, value in weights.items()}
                      for name, weights in snapshot["states"].items()}
        else:
            states = {name: {key[7:]: value.clone() for key, value in weights.items() if key.startswith("module.")}
                      for name, weights in snapshot["ema"].items()}
        del snapshot
        best = selection
        atomic_save({"configuration": backbone, "selection": best, "states": states, "epoch_requirement": rule}, eligible)
        del states
        print(f"Minimum-epoch checkpoint saved | {best['step']:,} paired updates | from {filename}", flush=True)
    return best


def watch(output, raw_cache, deadline):
    torch.set_num_threads(1)
    benchmark = _json(output / "native_benchmark.json")
    raw = _json(raw_cache / "raw_train_cache.json")
    rule = epoch_requirement(raw["usable_spectra"], benchmark["batch_size"] - benchmark["paired_per_batch"])
    if deadline.tzinfo is None:
        raise ValueError("Deadline must include a time zone")
    status = output / "native_epoch_requirement.json"
    write_json(status, {**rule, "stage": "armed"})
    report_path = output / "native_training_report.json"
    while datetime.now(deadline.tzinfo) < deadline:
        try:
            best = capture_eligible_pair(output, rule)
            complete = report_path.exists()
            if complete:
                report = _json(report_path)
                if report["optimizer_steps_per_arm"] < rule["first_eligible_update_per_arm"] or best is None:
                    write_json(status, {**rule, "stage": "minimum_epochs_unmet"})
                    return
            if best is not None:
                write_json(status, {**rule, "stage": "complete" if complete else "qualified",
                                    "selected_update_per_arm": best["step"]})
            if complete:
                return
        except (OSError, EOFError, RuntimeError) as error:
            print(f"Eligible checkpoint temporarily unavailable: {error}", flush=True)
        sleep(30)
    write_json(status, {**rule, "stage": "deadline"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw-cache", required=True, type=Path)
    parser.add_argument("--deadline", required=True)
    args = parser.parse_args()
    watch(args.output, args.raw_cache, datetime.fromisoformat(args.deadline))


if __name__ == "__main__":
    main()

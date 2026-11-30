"""Continue the CPU peak-bag pilot and coordinate final checkpoint selection."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from .mist_experiment import write_text


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(path, payload):
    write_text(path, json.dumps(payload, indent=2) + "\n")


def run(args):
    state_path = args.output / "coordinator_status.json"
    cutoff = datetime.fromisoformat(args.deadline)
    if cutoff.tzinfo is None:
        raise ValueError("Auxiliary deadline must have a UTC offset")
    _write(args.output / "selection_enabled.json", {"deadline": cutoff.isoformat(),
                                                   "unlabeled_data": str(args.unlabeled_data.resolve())})

    def set_stage(stage, **fields):
        _write(state_path, {"stage": stage, "local_time": datetime.now(cutoff.tzinfo).isoformat(), **fields})

    set_stage("waiting_for_pilot")
    while datetime.now(cutoff.tzinfo) < cutoff:
        status = _read(args.output / "status.json")
        if status.get("stage") == "training_complete":
            if status.get("phase") == "full":
                set_stage("complete")
                return
            break
        if status and (datetime.now().timestamp() - (args.output / "status.json").stat().st_mtime > 600):
            set_stage("pilot_stalled")
            return
        sleep(10)
    if datetime.now(cutoff.tzinfo) >= cutoff:
        set_stage("deadline")
        return
    log = args.output / "full.log"
    set_stage("training", log=str(log))
    with log.open("a", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", "spectrum_encoder_module.peak_bag_aux",
                                 "--raw-cache", str(args.raw_cache), "--output", str(args.output), "--threads", "2",
                                 "--phase", "full", "--validate-every", "900", "--minutes", "600",
                                 "--deadline", args.deadline], stdout=stream, stderr=subprocess.STDOUT, check=False)
    set_stage("complete" if result.returncode == 0 else "worker_failed", returncode=result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--unlabeled-data", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

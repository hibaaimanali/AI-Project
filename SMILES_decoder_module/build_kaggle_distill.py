"""Package the private Kaggle run for MS-GPT distillation and evaluation."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OWNER = "strictsphagetti"
OVERLAY = (
    "SMILES_decoder_module/distill.py",
    "SMILES_decoder_module/distill_data.py",
    "SMILES_decoder_module/factorized.py",
    "SMILES_decoder_module/generate.py",
    "spectrum_encoder_module/finetune_data.py",
    "spectrum_encoder_module/full_pipeline.py",
    "spectrum_encoder_module/native_mist.py",
)


SETUP = '''
import base64
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

inputs = Path("/kaggle/input")
run = Path("/kaggle/working/msgpt_distill")
run.mkdir(exist_ok=True)
source = Path("/tmp/msgpt_source")
source.mkdir(exist_ok=True)

def mounted(name, *, size=None):
    matches = [path for path in inputs.rglob(name) if size is None or path.stat().st_size == size]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one mounted {name}; found {matches}")
    return matches[0]

assets = mounted("casmi-recursive-sha256.json").parent
lock = mounted("casmi-wheel-lock.txt")
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                "--find-links", str(lock.parent), "-r", str(lock)], check=True)
base = assets / "casmi_source_bundle"
if base.is_dir():
    shutil.copytree(base, source, dirs_exist_ok=True)
else:
    with ZipFile(assets / "casmi_source_bundle.zip") as archive:
        archive.extractall(source)
with ZipFile(BytesIO(base64.b64decode(overlay))) as archive:
    archive.extractall(source)
weights = assets / "ms_gpt_mlm.pt"
mist = assets / "recursive_mist.ckpt"
checksums = json.loads((assets / "casmi-recursive-sha256.json").read_text())
for path in (weights, mist):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checksums[path.name]:
            raise RuntimeError(f"Mounted weights changed: {path.name}")
(source / "SMILES_decoder_module/MS-GPT/ms_gpt_mlm.pt").symlink_to(weights)
data = mounted("train.parquet", size=3033286496)
env = dict(os.environ, PYTHONPATH=str(source), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
import torch
if not torch.cuda.is_available():
    raise RuntimeError("The Kaggle run requires a GPU accelerator")
print("MSGPT_GPU", [(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())], flush=True)
'''


RUN = '''
def module(name, *flags):
    return [sys.executable, "-u", "-m", name, *map(str, flags)]

def execute(command, gpu="0"):
    subprocess.run(command, cwd=source, env=dict(env, CUDA_VISIBLE_DEVICES=gpu), check=True)

split = Path("/tmp/msgpt_split")
split.mkdir(exist_ok=True)
split_code = (
    "from pathlib import Path; import sys; "
    "from spectrum_encoder_module.finetune_data import split_dataset; "
    "print(split_dataset(Path(sys.argv[1]), Path(sys.argv[2]), 4), flush=True)"
)
execute([sys.executable, "-u", "-c", split_code, str(data), str(split)])
expected = (1015843, 1024, 5000)
metadata = json.loads((split / "split.json").read_text())
observed = tuple(metadata[key] for key in ("selected_train_rows", "validation_spectra", "test_spectra"))
if observed != expected:
    raise RuntimeError(f"Unexpected split sizes {observed}")

def benchmark(stem, checkpoint=None):
    command = module("spectrum_encoder_module.full_pipeline",
                     "--data", split / "test.parquet", "--checkpoint", mist,
                     "--database", run / f"{stem}.sqlite", "--summary", run / f"{stem}.json",
                     "--decoder-batch-size", 16, "--batch-size", 64, "--ranking-workers", 4, "--samples", 25)
    return command if checkpoint is None else [*command, "--decoder-checkpoint", str(checkpoint)]

teacher_command = benchmark("teacher_predicted")
teacher_process = None
if torch.cuda.device_count() >= 2:
    teacher_process = subprocess.Popen(teacher_command, cwd=source, env=dict(env, CUDA_VISIBLE_DEVICES="1"))
else:
    execute(teacher_command)
try:
    execute(module("SMILES_decoder_module.distill_data", "--data", data, "--prior", split,
                   "--output", run, "--workers", 4))
    attempts = []
    for reduction in (0.33, 0.25):
        label = f"reduce_{round(100 * reduction)}"
        execute(module("SMILES_decoder_module.distill", "--output", run, "--reduction", reduction,
                       "--target-epoch-minutes", 60, "--epochs", 3, "--batch-size", 24))
        if teacher_process is not None and teacher_process.wait() != 0:
            raise RuntimeError("The released-decoder benchmark failed")
        execute(benchmark(label + "_predicted", run / label / "student.pt"))
        teacher = json.loads((run / "teacher_predicted.json").read_text())["overall"]
        student = json.loads((run / f"{label}_predicted.json").read_text())["overall"]
        metrics = ("mrr_at_25", "hits_at_1", "hits_at_25")
        retention = {metric: student[metric] / teacher[metric] for metric in metrics}
        report = json.loads((run / label / "training_report.json").read_text())
        comparison = {"training": report, "teacher": {metric: teacher[metric] for metric in metrics},
                      "student": {metric: student[metric] for metric in metrics},
                      "retention": retention, "rows": teacher["rows"],
                      "meets_target": all(value >= 0.95 for value in retention.values())}
        attempts.append(comparison)
        selected = next((attempt for attempt in attempts if attempt["meets_target"]),
                        max(attempts, key=lambda attempt: attempt["retention"]["mrr_at_25"]))
        (run / "summary.json").write_text(json.dumps({"target": 0.95, "selected": selected, "attempts": attempts},
                                                    indent=2) + "\\n", encoding="utf-8")
        print("MSGPT_RETENTION", label, retention, flush=True)
        if comparison["meets_target"]:
            break
finally:
    if teacher_process is not None and teacher_process.poll() is None:
        teacher_process.terminate()
        teacher_process.wait()
'''


def build(destination):
    destination.mkdir(parents=True, exist_ok=True)
    content = BytesIO()
    with ZipFile(content, "w", ZIP_DEFLATED) as archive:
        for name in OVERLAY:
            code = (ROOT / name).read_text(encoding="utf-8-sig")
            if name.endswith("/finetune_data.py"):
                # Kaggle's Python can precede the stdlib map(buffersize=...) option.
                code = code.replace(", buffersize=2 * workers", "")
            compile(code, name, "exec")
            archive.writestr(name, code)
    setup = f"overlay = {b64encode(content.getvalue()).decode()!r}\n" + SETUP
    cells = []
    for code in (setup, RUN):
        compile(code, "<Kaggle notebook cell>", "exec")
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": code.splitlines(keepends=True)})
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
    meta = {"id": f"{OWNER}/casmi-msgpt-layer-distillation", "title": "CASMI MS-GPT Layer Distillation",
            "code_file": "msgpt_layer_distillation.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{OWNER}/casmi-recursive-mist-assets"],
            "kernel_sources": [f"{OWNER}/casmi-offline-wheels"],
            "competition_sources": ["enveda-casmi26-molecule-id-mass-spectra"]}
    (destination / meta["code_file"]).write_text(json.dumps(notebook), encoding="utf-8")
    (destination / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)

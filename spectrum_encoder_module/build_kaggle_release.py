"""Package the distilled CASMI inference notebook and its Kaggle model dataset."""

import argparse
from base64 import b64encode
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent.parent
ENCODER = ROOT / "spectrum_encoder_module"
DECODER = ROOT / "SMILES_decoder_module"
ARTIFACTS = ENCODER / "artifacts"
RELEASE = ARTIFACTS / "casmi_distilled_release"
COMPETITION = "enveda-casmi26-molecule-id-mass-spectra"
DATASET = "casmi-distilled-model-assets"
NOTEBOOK = "casmi-distilled-inference"
MANIFEST = "casmi-distilled-model-sha256.json"
BUDDY_ASSETS = (
    "common_db_v1.0.msbdb", "formula_db_v1.0.msbdb",
    "ml_v2.1.0.joblib", "ml_compatibility_v2.0.1.joblib",
)
CATALOG_DATASET = "casmi-structure-retrieval-catalog"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def stage_models(owner):
    folder = RELEASE / "models"
    folder.mkdir(parents=True, exist_ok=True)
    decoder = ARTIFACTS / "msgpt_layer_distill/kaggle_results/msgpt_distill/reduce_33/student.pt"
    sources = {
        "mist_reduce_25.ckpt": ARTIFACTS / "mist_layer_distill/reduce_25/student.ckpt",
        "msgpt_reduce_33.pt": decoder,
        **{name: ARTIFACTS / "pretrained_tools/buddy_data" / name for name in BUDDY_ASSETS},
    }
    checksums = {}
    for name, source in sources.items():
        target = folder / name
        checksums[name] = sha256(source)
        if not target.is_file() or checksums[name] != sha256(target):
            copyfile(source, target)
    write_json(folder / MANIFEST, checksums)
    write_json(folder / "dataset-metadata.json", {
        "id": f"{owner}/{DATASET}", "title": "CASMI Distilled Model Assets",
        "subtitle": "MIST reduce_25, MS-GPT reduce_33, and BUDDY v2.1.0 inference files",
        "description": (
            "Inference inputs for the CASMI distilled pipeline. "
            "MIST reduce_25 has 54,201,252 parameters and MS-GPT reduce_33 has 100,560,384. "
            "BUDDY v2.1.0 model and database files are from https://github.com/Philipbear/msbuddy. "
            "The SHA-256 manifest covers all six binary inputs."
        ),
        "licenses": [{"name": "other"}],
    })


def bundled_source():
    ms_gpt = DECODER / ".upstream"
    mist = ARTIFACTS / "mist-upstream"
    files = {path.relative_to(ROOT).as_posix(): path
             for folder in (ENCODER, DECODER) for path in sorted(folder.glob("*.py"))
             if path.name != Path(__file__).name}
    files.update({path.relative_to(ROOT).as_posix(): path for path in (
        DECODER / ".tokenizer/tokenizer.json", DECODER / "MS-GPT/mlm_pretraining.yaml", ms_gpt / "LICENSE",
        *sorted((ms_gpt / "src/ms_gpt").rglob("*.py")),
    )})
    files.update({path.relative_to(mist / "src").as_posix(): path
                  for path in sorted((mist / "src/mist").rglob("*.py"))})
    files.update({f"mist-notices/{path.name}": path for path in (
        mist / "LICENSE.md", mist / "NOTICE.md", *sorted((mist / "LICENSES").glob("*.txt")),
    )})
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for name, path in sorted(files.items()):
            bundle.writestr(name, path.read_bytes())
    return b64encode(archive.getvalue()).decode("ascii")


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


def runtime_cells():
    expected = json.loads((RELEASE / "models" / MANIFEST).read_text(encoding="utf-8"))
    archive = "\n".join(f"    {line!r}" for line in wrap(bundled_source(), 116))
    setup = f"""from base64 import b64decode
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

inputs = Path("/kaggle/input")
working = Path("/kaggle/working")

def mounted(name):
    matches = [path for path in inputs.rglob(name) if path.is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one mounted {{name}}. Found {{matches}}")
    return matches[0]

assets = mounted({MANIFEST!r}).parent
lock = mounted("casmi-distilled-wheel-lock.txt")
expected = {expected!r}
if json.loads((assets / {MANIFEST!r}).read_text()) != expected:
    raise RuntimeError("Model manifest differs from the notebook release")
for name, checksum in expected.items():
    with (assets / name).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checksum:
            raise RuntimeError(f"Model asset checksum mismatch for {{name}}")

subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                "--find-links", str(lock.parent), "-r", str(lock)], check=True)
source_folder = TemporaryDirectory(prefix="casmi-distilled-")
source = Path(source_folder.name)
environment = dict(os.environ, PYTHONPATH=str(source), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
"""
    extract = f"""# Embedded project and upstream inference source, tokenizer, and license files.
source_archive = (
{archive}
)
with ZipFile(BytesIO(b64decode(source_archive))) as bundle:
    bundle.extractall(source)
del source_archive
"""
    source_cell = code(extract)
    source_cell["metadata"] = {"jupyter": {"source_hidden": True}}
    return [code(setup), source_cell]


def write_notebook(folder, filename, cells):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / filename, {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}},
        "nbformat": 4, "nbformat_minor": 4,
    })


def write_kernel_metadata(folder, owner, slug, title, filename, *, competition=False, gpu=True, extra_datasets=()):
    metadata = {
        "id": f"{owner}/{slug}", "title": title,
        "code_file": filename, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": gpu, "enable_internet": False,
        "dataset_sources": [f"{owner}/{DATASET}", *extra_datasets],
        "kernel_sources": [f"{owner}/casmi-distilled-offline-wheels"],
        "competition_sources": [COMPETITION] if competition else [],
    }
    if gpu:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    write_json(folder / "kernel-metadata.json", metadata)


def stage_notebook(owner):
    folder = RELEASE / "notebook"
    introduction = """# CASMI distilled inference

BUDDY ranks formulas from the measured precursor and fragment peaks. Distilled MIST assigns peaks under each formula hypothesis and predicts a 4,096-bit Morgan fingerprint. Distilled MS-GPT uses that formula and fingerprint to generate structures. A separate search ranks exact-formula COCONUT and PubChemLite structures by Tanimoto similarity at a 0.40 fingerprint cutoff. It merges catalog hits with measured spectral matches and generated candidates and writes one validated row per molecule in sample submission order.

| Inference component | Size |
| --- | ---: |
| MIST `reduce_25` | 54,201,252 parameters |
| MS-GPT `reduce_33` | 100,560,384 parameters |
| BUDDY v2.1.0 | About 5.45 million neural parameters plus 1,200 LightGBM trees |

Kaggle mounts the competition data, the model dataset, and the offline wheel build. The notebook includes the inference source and runs with a GPU and Internet disabled.
"""
    inference = """from shutil import copyfile
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU accelerator before running inference")
print("CUDA accelerator", torch.cuda.get_device_name(0), flush=True)

data = mounted("test.parquet").parent
run = working / "casmi_distilled_run"
command = [sys.executable, "-u", "-m", "spectrum_encoder_module.casmi_submission",
           "--data", str(data / "test.parquet"),
           "--training", str(data / "train.parquet"),
           "--sample", str(data / "sample_submission.csv"),
           "--checkpoint", str(assets / "mist_reduce_25.ckpt"),
           "--decoder-checkpoint", str(assets / "msgpt_reduce_33.pt"),
           "--formula-source", "buddy", "--buddy-data-dir", str(assets),
           "--conditioned-mist", "--formulas", "8", "--representatives", "2",
           "--structure-catalog", str(mounted("casmi-structure-catalog.parquet")),
           "--samples", "32", "--batch-size", "24", "--output", str(run)]
subprocess.run(command, cwd=source, env=environment, check=True)

report = json.loads((run / "submission_report.json").read_text())
if report["mist"]["parameters"] != 54_201_252:
    raise RuntimeError("Unexpected MIST parameter count")
if report.get("decoder_parameters", 100_560_384) != 100_560_384:
    raise RuntimeError("Unexpected MS-GPT parameter count")
copyfile(run / "submission.csv", working / "submission.csv")
copyfile(run / "submission_report.json", working / "submission_report.json")
print(json.dumps({key: report[key] for key in (
    "rows", "candidate_count", "decoded_prompts", "molecules_with_buddy_formulas", "mist", "structure_catalog",
)}, indent=2), flush=True)
"""
    filename = "CASMI_Distilled_Kaggle.ipynb"
    write_notebook(folder, filename, [
        markdown(introduction), markdown("## Verify and install offline inputs"), *runtime_cells(),
        markdown("## Generate and validate the submission"), code(inference),
    ])
    write_kernel_metadata(folder, owner, NOTEBOOK, "CASMI Distilled Inference", filename, competition=True,
                          extra_datasets=(f"{owner}/{CATALOG_DATASET}",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--models-only", action="store_true")
    args = parser.parse_args()
    stage_models(args.owner)
    if not args.models_only:
        stage_notebook(args.owner)


if __name__ == "__main__":
    main()

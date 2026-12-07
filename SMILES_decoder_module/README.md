# MS-GPT decoder smoke test

This runs the downloaded MS-GPT decoder on a known molecule. It computes a radius-2 Morgan fingerprint and molecular formula with RDKit, samples SAFE sequences from the checkpoint, and decodes them into candidate SMILES. It reports the number of valid samples and whether any candidate recovers the reference connectivity. The formula and fingerprint come from the reference structure, so this measures decoder behavior in isolation.

## Run in PowerShell

From the project root, use the shared `.venv`. The first command uses acetaminophen. The second uses a labeled structure from CASMI's `train.parquet`.

```powershell
& .\.venv\Scripts\python.exe -X utf8 .\SMILES_decoder_module\generate.py
& .\.venv\Scripts\python.exe -X utf8 .\SMILES_decoder_module\generate.py --smiles 'CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21' --samples 8
```

## Recreate the environment

From the project root, use Python 3.14 and Git. Place the downloaded `ms_gpt_mlm.pt` and its `mlm_pretraining.yaml` in `SMILES_decoder_module/MS-GPT/`.

```powershell
git clone https://github.com/VIKI623/MS-GPT.git .\SMILES_decoder_module\.upstream
git -C .\SMILES_decoder_module\.upstream checkout ec032f87dcaa54c6380176c2f959e11335440ae5
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r .\SMILES_decoder_module\requirements.txt
New-Item -ItemType Directory -Path .\SMILES_decoder_module\.tokenizer -Force | Out-Null
Invoke-WebRequest -Uri 'https://huggingface.co/datamol-io/safe-gpt/resolve/3d5fa09/tokenizer.json' -OutFile .\SMILES_decoder_module\.tokenizer\tokenizer.json
```

The CPU environment is sufficient for this test. With a CUDA-enabled PyTorch installation, `--device auto` uses the GPU when available. The script uses the upstream architecture and tokenizer loader and loads the checkpoint with `weights_only=True`.
## Joint CASMI fingerprint adaptation

Run `python -m SMILES_decoder_module.casmi_joint --output <run-directory>` from the repository root. The experiment uses an existing Fragment MIST checkpoint, the released-style decoder fine-tuned on predicted fingerprints, and the saved inferred-formula holdout. It first mines generated compounds with the same formula and different connectivity from training spectra. Then it updates a fingerprint residual head on frozen MIST features and the decoder’s fingerprint conditioning projections.

The decoder sees continuous probabilities on the strongest fingerprint bits plus 16 weighted summary tokens covering all bits. Training combines token cross-entropy, a fingerprint overlap loss, and a preference for the bits that distinguish the true structure from a mined isomer. Validation selects checkpoints by the number of exact structures recovered at a fixed draw budget, with mean reciprocal rank breaking ties. The same-budget inferred-formula comparison uses a separate 144-molecule cohort and writes molecule-level MRR@25 to `scores.json`.

# AI-Project

This project ranks candidate small-molecule structures from tandem mass spectra for Enveda CASMI 2026. Recursive MIST estimates which molecular substructures are present, a separate formula inference step narrows the chemical search space, and MS-GPT generates candidate structures. A spectral-library search and a joint ranking step turn the candidates into one submission row per molecule.

## Current pipeline

1. **Encode each measured spectrum.** Recursive MIST keeps up to 48 usable fragment peaks. The 14 strongest get individual attention tokens, and an intensity-weighted summary represents all retained peaks. This preserves weaker fragment evidence while limiting the cost of attention. The widened encoder has about 72.3 million learned parameters and predicts a 4,096-bit, radius-2 Morgan fingerprint. The checkpoint carries the calibrated threshold used to turn probabilities into bits. The native encoder uses measured peak m/z and intensity, so it can produce fingerprints when the molecular formula is unknown. [Native encoder](spectrum_encoder_module/native_mist.py), [fingerprint inference](spectrum_encoder_module/raw_inference.py)
2. **Infer candidate molecular formulas.** The pipeline groups spectra by molecule ID. It converts observed precursor m/z and recorded adducts into neutral-mass hypotheses, then scores formulas using mass agreement, fragment subcomposition support, and formula frequencies from the labeled training data. It considers several formulas because a measured mass can fit multiple compositions and a wrong formula can exclude the correct structure from the decoder's search. [Formula inference](spectrum_encoder_module/casmi_formula.py)
3. **Generate candidate structures.** The pipeline selects representative fingerprints for each molecule, so distinct readings can contribute without decoding every spectrum. MS-GPT conditions on a fingerprint and a formula and samples SAFE strings, which are converted to SMILES. The fingerprint constrains substructures and the formula constrains elemental composition. Identical fingerprint and formula prompts share one candidate pool in SQLite. When a molecule has fewer than five mass-compatible candidates, the decoder can try additional formula hypotheses. [Submission runner](spectrum_encoder_module/casmi_submission.py), [decoder setup](SMILES_decoder_module/README.md)
4. **Retrieve and rank candidates.** The labeled training Parquet supplies mass-compatible structures and reference spectra. Spectral matching compares same-adduct readings with precursor m/z within 20 ppm. Strong reference matches can rank first. Exact-mass agreement and fingerprint similarity help rank the remaining generated and retrieved structures. A training-library fallback covers molecules that still have an empty candidate list. [Spectral match implementation](spectrum_encoder_module/casmi_library.py), [submission runner](spectrum_encoder_module/casmi_submission.py)
5. **Validate and export.** The pipeline writes one row per molecule with up to 25 ranked SMILES. It uses sample CSV order when the sample IDs match the test IDs. It validates SMILES and deduplicates structures using RDKit tautomer canonicalization and the first InChIKey block. The inference directory records formula hypotheses, ranked candidates, and a report with hashes and coverage counts. Competition mean reciprocal rank uses the position of the first correct structure. Fingerprint Tanimoto measures overlap between predicted and reference bits. [Scoring implementation](spectrum_encoder_module/casmi_scoring.py)

## Run inference

Set up CUDA-enabled PyTorch, the pinned MS-GPT dependencies and assets, and the pinned MIST source. Place the official competition files `train.parquet`, `test.parquet`, and `sample_submission.csv` together. Download the selected Recursive MIST weights from the four-cycle run to `spectrum_encoder_module/artifacts/mist_recursive_kaggle/selected.ckpt`. The Kaggle notebook takes a mounted checkpoint under the same filename. [Decoder setup](SMILES_decoder_module/README.md), [MIST setup and offline asset layout](spectrum_encoder_module/README.md), [competition data](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data), [four-cycle run](https://www.kaggle.com/code/strictsphagetti/mist-four-cycle-experiment)

Run from the repository root in PowerShell.

```powershell
$data = 'enveda-CASMI26-molecule-id-mass-spectra'
$weights = 'spectrum_encoder_module/artifacts/mist_recursive_kaggle/selected.ckpt'
& .\.venv\Scripts\python.exe -X utf8 -u -m spectrum_encoder_module.casmi_submission `
    --data "$data/test.parquet" --training "$data/train.parquet" --sample "$data/sample_submission.csv" `
    --checkpoint $weights --output 'spectrum_encoder_module/artifacts/casmi_recursive_submission' `
    --formulas 8 --representatives 2 --samples 32
```

The runner writes `submission.csv` in the output directory. Rerun with the same inputs and sampling options to reuse its saved fingerprints and decoded prompts. Use a fresh output directory when changing the checkpoint, test file, or sampling settings. For offline Kaggle inference, use the mounted-assets workflow. [CASMI_Submission.ipynb](CASMI_Submission.ipynb)

## Encoder training and selection

The current Recursive MIST checkpoint came from four cycles of distillation, regrowth, and training. The selected checkpoint came from cycle 3 and scored **0.3732 mean fingerprint Tanimoto** at threshold **0.40** on **8,192 CASMI validation spectra**. The recorded checkpoint reload gives the same score after cycle 4. [Cycle results](experiments/results/mist_recursive_kaggle/mist-cycle-events.jsonl)

Version 2 of the continuation notebook starts from those selected weights and is configured for five hours on two T4 GPUs using PyTorch DistributedDataParallel. Each optimizer update uses 2,048 spectra across two 512-spectrum microbatches per GPU. The loss is one minus soft Tanimoto, averaged across spectra, so the training objective directly rewards overlap with the sparse target fingerprints. Periodic and final validation recalibrate the bit threshold on the held-out split. The run saves the best validation weights to `selected.ckpt` and the final weights to `continued.ckpt`. The saved 0.3732 score is the starting checkpoint result. [Continuation notebook](https://www.kaggle.com/code/strictsphagetti/recursive-mist-ddp-continuation), [local notebook source](spectrum_encoder_module/artifacts/kaggle_mist_smoke/continuation/mist_dual_t4_smoke.ipynb)

## Experiments and local files

Earlier encoders, decoder baselines, Kaggle experiments, and their recorded results are indexed below. The GitHub copy carries code, notebooks, reports, and run summaries. Downloaded datasets, learned checkpoints, and detailed local evaluation files stay in the workspace outside Git. Generated caches and recovery files removed in the cleanup are listed with regeneration commands. [Experiment index](experiments/README.md)

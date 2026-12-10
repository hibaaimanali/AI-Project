# AI-Project

This project ranks candidate small-molecule structures from tandem mass spectra for Enveda CASMI 2026. BUDDY ranks molecular formulas, the fingerprint encoder predicts molecular substructures, and MS-GPT uses both to generate candidate structures. A spectral-library search and a joint ranking step turn the candidates into one submission row per molecule.

## Current pipeline

1. **Encode each measured spectrum.** Recursive MIST keeps up to 48 usable fragment peaks. The 14 strongest get individual attention tokens, and an intensity-weighted summary represents all retained peaks. This preserves weaker fragment evidence while limiting the cost of attention. The widened encoder has about 72.3 million learned parameters and predicts a 4,096-bit, radius-2 Morgan fingerprint. The checkpoint carries the calibrated threshold used to turn probabilities into bits. The native encoder uses measured peak m/z and intensity, so it can produce fingerprints when the molecular formula is unknown. [Native encoder](spectrum_encoder_module/native_mist.py), [fingerprint inference](spectrum_encoder_module/raw_inference.py)
2. **Rank candidate molecular formulas with BUDDY.** BUDDY uses observed precursor m/z, the recorded adduct, and fragment peaks. The pipeline combines ranked formulas across repeat readings for each molecule. It uses the standalone mass-and-fragment ranker when BUDDY has no usable result or to fill missing formula slots. [BUDDY integration](spectrum_encoder_module/buddy_formula.py)
3. **Generate candidate structures.** The pipeline selects representative fingerprints for each molecule, so distinct readings can contribute without decoding every spectrum. MS-GPT conditions on a fingerprint and a formula and samples SAFE strings, which are converted to SMILES. The fingerprint constrains substructures and the formula constrains elemental composition. Identical fingerprint and formula prompts share one candidate pool in SQLite. When a molecule has fewer than five mass-compatible candidates, the decoder can try additional formula hypotheses. [Submission runner](spectrum_encoder_module/casmi_submission.py), [decoder setup](SMILES_decoder_module/README.md)
4. **Retrieve and rank candidates.** The labeled training Parquet supplies mass-compatible structures and reference spectra. Spectral matching compares same-adduct readings with precursor m/z within 20 ppm. Strong reference matches can rank first. Exact-mass agreement and fingerprint similarity help rank the remaining generated and retrieved structures. A training-library fallback covers molecules that still have an empty candidate list. [Spectral match implementation](spectrum_encoder_module/casmi_library.py), [submission runner](spectrum_encoder_module/casmi_submission.py)
5. **Validate and export.** The pipeline writes one row per molecule with up to 25 ranked SMILES. It uses sample CSV order when the sample IDs match the test IDs. It validates SMILES and deduplicates structures using RDKit tautomer canonicalization and the first InChIKey block. The inference directory records formula hypotheses, ranked candidates, and a report with hashes and coverage counts. Competition mean reciprocal rank uses the position of the first correct structure. Fingerprint Tanimoto measures overlap between predicted and reference bits. [Scoring implementation](spectrum_encoder_module/casmi_scoring.py)

## Run inference

The distilled Kaggle pipeline uses BUDDY v2.1.0 to rank formulas, MIST `reduce_25` to encode each formula hypothesis at its checkpoint threshold of 0.35, and MS-GPT `reduce_33` to generate candidates from the matching formula and fingerprint. It also ranks COCONUT and PubChemLite structures for the top three inferred formulas using binary Tanimoto at a separate 0.40 cutoff. Strong measured spectral matches lead the output, followed by interleaved catalog and pipeline candidates. The notebook writes `submission.csv` and `submission_report.json` and mounts the model files, structure catalog, offline dependencies, and official competition inputs. [Kaggle notebook](https://www.kaggle.com/code/strictsphagetti/casmi-distilled-inference) · [Model assets](https://www.kaggle.com/datasets/strictsphagetti/casmi-distilled-model-assets)

The presentation walkthrough uses two embedded MassBank spectra. It plots the measured peaks and active fingerprint bits, shows BUDDY's formula ranking, and compares MS-GPT's candidate structures with the references. Regenerate it with `python -m spectrum_encoder_module.build_kaggle_walkthrough --owner strictsphagetti` after staging the model assets. [Kaggle walkthrough](https://www.kaggle.com/code/strictsphagetti/distilled-msms-walkthrough)

To regenerate the notebook and model upload directory from the local assets, run `python -m spectrum_encoder_module.build_kaggle_release --owner strictsphagetti` from the repository root. The generated files are under `spectrum_encoder_module/artifacts/casmi_distilled_release`. Build the catalog with `python -m spectrum_encoder_module.casmi_structure_catalog --inputs <catalog-download-directory> --output <catalog-upload-directory> --owner strictsphagetti`. For standalone inference, pass `--conditioned-mist`, the MIST student as `--checkpoint`, the MS-GPT student as `--decoder-checkpoint`, the BUDDY assets directory as `--buddy-data-dir`, and the catalog Parquet as `--structure-catalog`.

### Recursive MIST pipeline

Set up CUDA-enabled PyTorch, the pinned MS-GPT dependencies and assets, and the pinned MIST source. Place the official competition files `train.parquet`, `test.parquet`, and `sample_submission.csv` together. Download the selected Recursive MIST weights from the four-cycle run to `spectrum_encoder_module/artifacts/mist_recursive_kaggle/selected.ckpt`. The Kaggle notebook takes a mounted checkpoint under the same filename. [Decoder setup](SMILES_decoder_module/README.md), [MIST setup and offline asset layout](spectrum_encoder_module/README.md), [competition data](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data), [four-cycle run](https://www.kaggle.com/code/strictsphagetti/mist-four-cycle-experiment)

The local runner defaults to BUDDY when its assets are present under `spectrum_encoder_module/artifacts/pretrained_tools/buddy_data`. BUDDY supplies formula hypotheses to MS-GPT, while the custom raw-peak encoder produces the fingerprints directly from the measured spectra. The current workspace already has the dependency and model files. On another machine, install `msbuddy==2.1.2` and call `msbuddy.download_data(path, include_compatibility=True)` once to prepare the offline assets. Use `--buddy-data-dir` for an alternate asset location. [BUDDY installation](https://github.com/Philipbear/msbuddy)

Run from the repository root in PowerShell.

```powershell
$data = 'enveda-CASMI26-molecule-id-mass-spectra'
$weights = 'spectrum_encoder_module/artifacts/mist_recursive_kaggle/selected.ckpt'
& .\.venv\Scripts\python.exe -X utf8 -u -m spectrum_encoder_module.casmi_submission `
    --data "$data/test.parquet" --training "$data/train.parquet" --sample "$data/sample_submission.csv" `
    --checkpoint $weights --formula-source buddy `
    --output 'spectrum_encoder_module/artifacts/casmi_buddy_submission' `
    --formulas 8 --representatives 2 --samples 32
```

The runner writes `submission.csv` in the output directory. Rerun with the same inputs and sampling options to reuse its saved fingerprints and decoded prompts. Use a fresh output directory when changing the formula source, checkpoint, test file, or sampling settings. Use `--formula-source heuristic` to resume an earlier heuristic run. The mounted-assets Kaggle notebook uses the heuristic when BUDDY assets are absent. [CASMI_Submission.ipynb](CASMI_Submission.ipynb)

### Experimental formula ranking

Pass `--formula-checkpoint` with a trained Fragment MIST checkpoint, `--formula-backbone` with its native MIST base checkpoint, and `--formula-metadata` with the encoder's adduct mapping JSON. This mode scores the candidate formulas against the available spectra for each molecule before choosing MS-GPT prompts.

To add formula proposals from public catalogs, build an offline index and pass it as `--formula-priors`. Mass-compatible catalog formulas can join the training and de novo proposals. They compete using the same Fragment MIST scores. The catalog index stores formula counts and source provenance. [COCONUT](https://coconut.naturalproducts.net/download) · [PubChemLite for Exposomics, August 2026](https://doi.org/10.5281/zenodo.22143400)

```powershell
& .\.venv\Scripts\python.exe -m spectrum_encoder_module.casmi_formula_priors `
    --coconut $coconutCsvZip --pubchemlite $pubchemLiteCsv --output $formulaIndex
```

The Fragment MIST trainer accepts `--rr-weight` to add a reciprocal-rank-weighted penalty for misordering mass-compatible formulas. Use `--prepared-data`, `--full-split`, `--checkpoint`, and `--max-updates` to compare it with cross-entropy using the same split, starting weights, and optimizer update count.

To evaluate an MS-GPT checkpoint adapted on Fragment MIST fingerprints, export the matching fingerprints with the same threshold used in training, then pass the file as `--fingerprints` and the adapted weights as `--decoder-checkpoint` to the submission runner.

```powershell
& .\.venv\Scripts\python.exe -m SMILES_decoder_module.casmi_adaptation `
    --fragment-run $fragmentRun --encode-data $spectraParquet --output $fingerprintFile
```

To combine complementary decoder runs on the same molecules, pass their `ranked_candidates.json` files to the fusion runner. It orders each structure by its best rank across the inputs, uses agreement to break ties, and verifies the merged CSV. Input order breaks remaining ties and sets molecule order.

```powershell
& .\.venv\Scripts\python.exe -m spectrum_encoder_module.casmi_fuse `
    --input $releasedCandidates $adaptedCandidates --output $fusedRun
```

## Encoder training and selection

The current Recursive MIST checkpoint came from four cycles of distillation, regrowth, and training. The selected checkpoint came from cycle 3 and scored **0.3732 mean fingerprint Tanimoto** at threshold **0.40** on **8,192 CASMI validation spectra**. The recorded checkpoint reload gives the same score after cycle 4. [Cycle results](experiments/results/mist_recursive_kaggle/mist-cycle-events.jsonl)

Version 2 of the continuation notebook starts from those selected weights and is configured for five hours on two T4 GPUs using PyTorch DistributedDataParallel. Each optimizer update uses 2,048 spectra across two 512-spectrum microbatches per GPU. The loss is one minus soft Tanimoto, averaged across spectra, so the training objective directly rewards overlap with the sparse target fingerprints. Periodic and final validation recalibrate the bit threshold on the held-out split. The run saves the best validation weights to `selected.ckpt` and the final weights to `continued.ckpt`. The saved 0.3732 score is the starting checkpoint result. [Continuation notebook](https://www.kaggle.com/code/strictsphagetti/recursive-mist-ddp-continuation), [local notebook source](spectrum_encoder_module/artifacts/kaggle_mist_smoke/continuation/mist_dual_t4_smoke.ipynb)

## Experiments and local files

Earlier encoders, decoder baselines, Kaggle experiments, and their recorded results are indexed below. The GitHub copy carries code, notebooks, reports, and run summaries. Downloaded datasets, learned checkpoints, and detailed local evaluation files stay in the workspace outside Git. Generated caches and recovery files removed in the cleanup are listed with regeneration commands. [Experiment index](experiments/README.md)

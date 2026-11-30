# CASMI spectrum encoder

The current competition workflow uses Recursive MIST. The released-MIST baseline below uses the pretrained Coley Group MIST MassSpecGym encoder. MIST predicts 4,096 radius-2 Morgan fingerprint probabilities from an MS/MS spectrum and its provided CASMI molecular formula. MS-GPT decodes from the thresholded fingerprint and the supplied formula. The separate notebook evaluation uses reference fingerprints directly.

## Set up MIST

Run from the project root in PowerShell with the [shared Python environment and decoder assets](../SMILES_decoder_module/README.md) set up.

```powershell
git clone https://github.com/coleygroup/MIST.git .\spectrum_encoder_module\artifacts\mist-upstream
git -C .\spectrum_encoder_module\artifacts\mist-upstream checkout 48e339be6535546c87ba4f6b81a0f787c2e4ac40
& .\.venv\Scripts\python.exe -m pip install -e .\spectrum_encoder_module\artifacts\mist-upstream
```

Download [mist_msg_noaug.ckpt](https://zenodo.org/records/23303289/files/mist_msg_noaug.ckpt?download=1) into the project root or `spectrum_encoder_module/artifacts/`. Use `--checkpoint` for another location.

Place the official CASMI files in the competition data directory. If you have the competition ZIP in the repository root, extract the labeled Parquet there once. The file is about 3 GB.

```powershell
& .\.venv\Scripts\python.exe -X utf8 -c "from zipfile import ZipFile; ZipFile('enveda-CASMI26-molecule-id-mass-spectra.zip').extract('train.parquet', 'enveda-CASMI26-molecule-id-mass-spectra')"
```

## Run the small CPU check

```powershell
& .\.venv\Scripts\python.exe -X utf8 -m spectrum_encoder_module.evaluate --device cpu --molecules 4 --samples 4
```

The defaults scan the first 8,192 Parquet rows and sample up to 512 unique molecules. Groups connected by Morgan Tanimoto of at least 0.65 stay together across partitions. The run uses one seeded representative spectrum per validation or test molecule. It selects the fingerprint threshold on the validation partition by mean Tanimoto, then applies it to the test partition. The pretrained weights are used as released.

The adapter filters peaks above precursor m/z + 1, square-root scales base-peak-normalized intensities, and uses MIST's subformula assignment at 20 ppm on up to 60 peaks. It passes up to 10 assigned fragments and the precursor formula token to MIST. Unsupported adducts, unsupported formulas, and spectra without usable fragment assignments are counted in the report. The checkpoint's adduct vocabulary covers a subset of CASMI's positive ions.

The run writes `spectrum_encoder_module/artifacts/mist_smoke_candidates.json` with encoder coverage, threshold sweep, test fingerprint metrics, and ranked decoder candidates. The test partition is held out from CASMI threshold calibration. Compound overlap with MassSpecGym pretraining has not been checked.

The earlier peak-transformer training entry point remains available as `python -m spectrum_encoder_module.train` for baseline experiments. The evaluation entry point now takes a released MIST checkpoint.

## Local fine-tuning and held-out evaluation

`Pipeline.ipynb` scores the fine-tuned MIST encoder and frozen MS-GPT on the saved 5,000-reading CASMI holdout. The notebook reads the validation-calibrated fingerprint threshold from the training report and reuses the supervisor's evaluation database. Each distinct fingerprint and molecular formula pair is decoded once.

Run the experiment from the project root with the [synthetic-augmented MSG checkpoint](https://zenodo.org/records/23303289/files/mist_msg_aug.ckpt?download=1), pinned RDKit 2026.03.3, decoder assets, and CUDA available. The pilot writes its compatibility metrics before the timed run. Keep the same output directory, checkpoint, and settings when resuming an interrupted experiment.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$mistData = 'enveda-CASMI26-molecule-id-mass-spectra/train.parquet'
$mistOutput = 'spectrum_encoder_module/artifacts/mist_casmi_9h'
$mistCheckpoint = 'spectrum_encoder_module/artifacts/mist_msg_aug.ckpt'
& .\.venv\Scripts\python.exe -X utf8 -m spectrum_encoder_module.finetune_mist pilot --data $mistData --output $mistOutput --checkpoint $mistCheckpoint
& .\.venv\Scripts\python.exe -X utf8 -m spectrum_encoder_module.mist_experiment --data $mistData --output $mistOutput --checkpoint $mistCheckpoint
```

After the pilot passes, the supervisor prepares the 40% training sample and runs nine hours of training with `[M-H]-` support. It evaluates the selected EMA checkpoint and the released baseline on the same holdout. `experiment_status.json` records the current stage, `training_status.json` reports timed progress, and `REPORT.md` summarizes MRR@25, hit rates, adduct coverage, and decoder reuse after both evaluations finish.

## Distilled MIST and raw-peak fingerprints

The distilled checkpoint uses MIST subformula features. The expanded checkpoint accepts measured peak arrays and optional precursor, ion, instrument, collision energy, and formula metadata. Both produce 4,096 radius-2 Morgan fingerprint probabilities. A reading needs at least one paired, finite, positive m/z and intensity. The expanded encoder keeps the 48 most intense usable peaks.

Run the following from the project root using the existing MIST environment and completed local fine-tuning artifacts.

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = 'enveda-CASMI26-molecule-id-mass-spectra/train.parquet'
$prior = 'spectrum_encoder_module/artifacts/mist_casmi_9h'
$out = 'spectrum_encoder_module/artifacts/mist_distill_expand'
& $python -m spectrum_encoder_module.distill_split --data $data --previous $prior --output "$out/splits"
& $python -m spectrum_encoder_module.distill_expand compare --data $data --prior $prior --output $out
& $python -m spectrum_encoder_module.raw_spectra --data $data --output $out
& $python -m spectrum_encoder_module.compress_teacher_codebook --prior $prior --output $out
$selected = "$out/fallback_codebook"
$unlabeled = 'enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
$deadline = (Get-Date).AddHours(9).ToString('o')
& $python -m spectrum_encoder_module.codebook_experiment --data $data --unlabeled-data $unlabeled --prior $prior --output $selected --raw-cache $out --deadline $deadline
```

The split preserves the original 5,000 test readings and reserves every reading from known test and validation molecules. The expanded model uses 8,192 validation readings across adducts. The selected student shares learned weight values within rows of its largest linear layers. Its checkpoint stores compact weight assignments and keeps the teacher’s full attention depth and width. Dense inference retains the original arithmetic cost. The supervisor checks the student’s validation Tanimoto against the teacher’s 0.01 margin, benchmarks the GPU backend, trains the expanded model, scores the holdout, and exports the unlabeled fingerprints. To resume, rerun the supervisor with the same paths and the original deadline.

This command predicts fingerprints for the unlabeled readings.

```powershell
& $python -m spectrum_encoder_module.raw_inference --data $unlabeled --checkpoint "$selected/expanded.ckpt" --output "$selected/competition_fingerprints.npz"
```

The export includes zero-based Parquet row indices, available formulas, and 512 packed bytes per prediction. Use `numpy.unpackbits(archive["fingerprint"], axis=1)` for the decoder's 4,096 input bits. Inference picks the validation-calibrated threshold for the availability of a formula on each reading.

## Resume the widened native MIST experiment

After Windows restarts, open PowerShell in the project root and run the following command with the existing `.venv` and CUDA environment.

```powershell
.\Resume-WideNative10h.ps1
```

The script reuses `spectrum_encoder_module/artifacts/mist_native_wide_10h` and the original 10-hour active training budget. The saved local run is complete. Rebuild the feature and teacher caches before starting training or reevaluation that needs them. [Regeneration commands](../experiments/README.md#local-data-and-regeneration) The trainer resumes the model, optimizer, EMA, sampler, and schedule from the last verified checkpoint. It can fall back to `resume_previous.pt` if the newest checkpoint fails verification. Host downtime is outside the active budget. A completed benchmark is reused, and run locks prevent a second supervisor or writer from starting while one is active.

`training_status.json` reports the active time remaining. The final holdout report and competition fingerprint export are linked from `result.json` in the run directory.

## CASMI competition submission

The competition scores one row per test `molecule_id`. Each `smiles` field lists up to 25 ranked structures separated by semicolons. The submission entry point uses the sample ID order when the sample and test ID sets match and removes duplicate structures using the competition's RDKit tautomer/InChIKey14 convention. Use `submission.csv` as a Kaggle Notebook output. The official notebook rules require offline execution within nine hours. [Official overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview), [official rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules), [official metric](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank).

Run this locally from the project root with the existing CUDA environment and widened checkpoint. An optional `--fingerprints` path reuses an already generated widened NPZ. Omitting it runs the widened encoder over the mounted test Parquet.

```powershell
$data = 'enveda-CASMI26-molecule-id-mass-spectra'
$wide = 'spectrum_encoder_module/artifacts/mist_native_wide_10h'
& .\.venv\Scripts\python.exe -X utf8 -u -m spectrum_encoder_module.casmi_submission `
    --data "$data/test.parquet" --training "$data/train.parquet" --sample "$data/sample_submission.csv" `
    --checkpoint "$wide/selected.ckpt" --output "$wide/casmi_submission"
```

The encoder reads measured fragments. Formula hypotheses use measured precursor m/z, the recorded adduct, fragment subcomposition support, and formula frequencies from the official training Parquet. MS-GPT samples structures from inferred formulas and widened fingerprints. The same training file supplies mass-compatible structures and reference spectra. Spectral matching compares fragment peaks for readings with the same adduct and precursor m/z within 20 ppm. Strong library hits can lead the ranked list, and precursor mass and fingerprint agreement score the remaining candidates. `submission_report.json`, `formula_hypotheses.json`, and `ranked_candidates.json` record the inputs and checks. `decoder_inputs.sqlite` supports restarts with the same sampling settings.

The recursive MIST Kaggle run uses `--formulas 8 --representatives 2 --samples 32` with its existing checkpoint. Kaggle replaces the downloadable example test file with hidden spectra when it scores a submission. The example file is suitable for checking runtime and output format.

### Offline Kaggle notebook inputs

Open [CASMI_Submission.ipynb](../CASMI_Submission.ipynb) in a GPU Notebook with internet disabled. Attach the official competition dataset and an assets dataset with the following layout. Set `CASMI_ASSETS` or `CASMI_DATA` in the first code cell if your mount paths differ.

```text
casmi-widened-assets/
  selected.ckpt
  mist/src/mist/
  project/spectrum_encoder_module/
  project/SMILES_decoder_module/
    requirements.txt
    MS-GPT/mlm_pretraining.yaml
    MS-GPT/ms_gpt_mlm.pt
    .upstream/src/ms_gpt/
    .tokenizer/tokenizer.json
  wheels/  (optional offline Linux wheelhouse)
```

Save the selected Recursive MIST checkpoint as `selected.ckpt` in the assets dataset. The local widened checkpoint also works for reproducing the earlier submission run. Include the MIST/MS-GPT sources and tokenizer from the environment setup above. Keep license files with the mounted sources. The notebook uses Python 3.12 or later, CUDA-enabled PyTorch, and the runtime dependencies listed in `SMILES_decoder_module/requirements.txt`, including RDKit 2026.03.3, Transformers 4.57.6 and SAFE-Mol 0.1.14. MIST relies on NumPy, pandas, h5py and PyYAML. If the runtime needs additional packages, attach Linux wheels for the notebook's Python version and any missing transitive dependencies. The notebook installs from those wheels with package index access disabled. An Ampere or later GPU uses the widened encoder's BF16 inference path. Older CUDA GPUs use FP32 for native encoding.

The notebook generates the fingerprints, infers formulas, and decodes ranked candidates from the attached datasets. Its final cell writes `/kaggle/working/submission.csv`.

## Oracle fingerprint comparison

The `run_pipeline` API can also evaluate an oracle fingerprint derived from each reference SMILES and decode it with the supplied formula.

SQLite stores a single candidate pool per exact fingerprint and formula pair, so rows with identical inputs share the same draws. Each stage resumes from its last committed batch. `DECODER_BATCH_SIZE` controls the number of unique inputs in one CUDA graph batch. Changing the batch size changes which draws each input receives.

The decoder replays CUDA graphs with a shared key/value cache. It starts by attending to a 32-token prefix of the cache and grows that prefix as needed, up to the model's original sequence limit. It also reuses the projected fingerprint and formula context across samples and tokens.

For staged runs with many samples per input, `ranking_workers` overlaps CPU chemistry normalization with GPU generation. It dispatches each distinct SAFE string once per batch and counts all its occurrences when ranking. Run from a Python script with the call under `if __name__ == "__main__":` when using workers. The default of zero runs normalization in the calling process.

For a two-arm MIST and oracle comparison, call `run_pipeline` with the MIST checkpoint and `staged=True`. Pass `encode_only=True` to stage the inputs and count unique pairs, then rerun with `encode_only=False` to decode and score.

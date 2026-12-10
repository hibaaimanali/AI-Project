# Experiments and results

## Saved experiments

| Experiment | Source and entry point | Results |
| --- | --- | --- |
| Data exploration and tutorial baseline | [EDA](../EDA.ipynb), [CASMI tutorial](../casmi-denovo-tutorial-notebook.ipynb), [peak-transformer baseline](../spectrum_encoder_module/train.py) | Notebook outputs and [encoder smoke metrics](results/smoke_encoder.metrics.json) |
| Released and fine-tuned MIST | [Released evaluation](../spectrum_encoder_module/evaluate.py), [fine-tuning supervisor](../spectrum_encoder_module/mist_experiment.py), [held-out evaluation notebook](../Pipeline.ipynb) | [9-hour report](results/mist_casmi_9h/REPORT.md), [paired comparison](results/mist_casmi_9h/comparison.json), [first-run incident](results/mist_casmi_9h/INCIDENT.md) |
| Distillation, codebook compression, raw-peak expansion, and blending | [Distillation](../spectrum_encoder_module/distill_expand.py), [codebook supervisor](../spectrum_encoder_module/codebook_experiment.py), [hybrid validation](../spectrum_encoder_module/hybrid_validation.py) | [Run reports](results/mist_distill_expand), [5,000-reading holdout](results/mist_distill_expand/fallback_codebook/test_report.json) |
| Native residual and binned peak-bag encoders | [Native supervisor](../spectrum_encoder_module/native_mist_experiment.py), [peak-bag experiment](../spectrum_encoder_module/peak_bag_experiment.py) | [Native results](results/mist_raw_residual_10h), [held-out residual versus control](results/mist_raw_residual_10h/test_report.json), [peak-bag validation](results/mist_raw_residual_10h/binned_baseline/validation.jsonl) |
| Local widened encoder | [Training supervisor](../spectrum_encoder_module/wide_native_experiment.py), [resume launcher](../Resume-WideNative10h.ps1) | [Holdout fingerprint results](results/mist_native_wide_10h/test_report.json), [runtime and recovery reports](results/mist_native_wide_10h), [example submission check](results/mist_native_wide_10h/casmi_submission/submission_report.json) |
| Recursive MIST and Kaggle continuation | [Training and notebook builder](../spectrum_encoder_module/artifacts/kaggle_mist_smoke), [submission packaging and hybrid experiment](../spectrum_encoder_module/artifacts/mist_recursive_kaggle) | [Four-cycle event log](results/mist_recursive_kaggle/mist-cycle-events.jsonl), [Kaggle example submission check](results/mist_recursive_kaggle/kaggle_baseline/casmi_inference/submission_report.json) |

## Losses for formula ranking and structure generation

MIST-CF trains on mass-compatible formula and adduct alternatives. This can help place the correct formula within the decoder's prompt budget. Formula MRR measures that step. Exact structure MRR also depends on whether the decoder produces the correct connectivity. [MIST-CF](https://pubs.acs.org/doi/full/10.1021/acs.jcim.3c01082)

On the saved Fragment MIST split, the median training spectrum ranked 24 formulas and the median test spectrum ranked 170.5. A better formula-ranking ablation would expand training shortlists toward the inference distribution and retain closely scoring mass- and fragment-compatible decoys. For structure retrieval, contrastive training can improve candidate rank while lowering fingerprint Tanimoto, so choose a checkpoint using the downstream task it will serve. [Small molecule retrieval from tandem mass spectrometry](https://arxiv.org/html/2602.16507v1)

The MS-GPT paper adapts the conditioning pathway on predicted fingerprints with token cross-entropy and a forward-KL penalty against the released model. It gives higher weight to misses whose predicted fingerprints still contain useful structural information. Our [decoder experiment](../SMILES_decoder_module/casmi_adaptation.py) compares token cross-entropy, token cross-entropy with a simpler KL penalty, and token cross-entropy with an exact-connectivity preference over a same-formula decoy. Evaluation holds the true formula fixed and compares exact generated structures using the same fingerprint threshold and draw budget. [MS-GPT](https://arxiv.org/html/2607.23607v2)

MS-BART tests sequence-level chemical feedback during adaptation. CoRe-Gen also preserves continuous fingerprint confidence in a differentiable bridge, so sequence loss can update the spectrum encoder. That is a candidate for joint training once a decoder-only baseline establishes how much the spectrum-conditioned objective helps. [MS-BART](https://arxiv.org/abs/2510.20615) · [CoRe-Gen](https://arxiv.org/html/2605.12980v2)

The 100-update formula loss comparison used the same starting weights and batches. Cross-entropy reached 0.8591 held-out formula MRR. Adding the reciprocal-rank term reached 0.8587, with a paired difference of −0.00035 and a 95% bootstrap interval of [−0.00138, +0.00063]. The catalog membership bonus was also flat overall at the tested weight. [Loss comparison](../spectrum_encoder_module/artifacts/casmi_mrr_ablation/comparison.json) · [Membership-bonus ablation](../spectrum_encoder_module/artifacts/casmi_formula_priors/benchmark.json)

| 192-molecule holdout | Correct formula in first three prompts | Correct structure at rank 1 | Structure MRR@25 | Decoder draws |
| --- | ---: | ---: | ---: | ---: |
| Heuristic formula ranking | 78 | 6 | 0.0326 | 25,864 |
| Learned Fragment MIST formula ranking | 116 | 6 | 0.0352 | 25,480 |
| Learned ranking with catalog formula proposals | 134 | 6 | 0.0352 | 21,640 |

Half the molecules were selected because their formulas were absent from the training catalog. In this cohort, catalog proposals led to prompting 25 more correct formulas than learned ranking alone, while exact generation stayed at eight molecules in both arms. [Paired molecule-level scores](../spectrum_encoder_module/artifacts/casmi_formula_priors/holdout/scores.json)

| Decoder objective, true formula supplied | Exact-structure MRR | Exact structures generated out of 384 |
| --- | ---: | ---: |
| Released checkpoint | 0.0383 | 16 |
| Token cross-entropy on MIST-predicted fingerprints | 0.0587 | 26 |
| Cross-entropy with same-formula structure preference | 0.0580 | 26 |
| Cross-entropy with a KL penalty against the released decoder | 0.0566 | 26 |

Each adapted arm used 400 updates on the same 2,048 training examples. The cross-entropy arm improved by 0.0204 MRR over the released checkpoint, with a paired 95% bootstrap interval of [+0.0087, +0.0347]. Neither auxiliary term improved on plain cross-entropy in this run. [Decoder loss scores](../spectrum_encoder_module/artifacts/casmi_decoder_loss/full/scores.json)

On a separate 144-molecule cohort with inferred formulas, the adapted decoder generated nine exact structures versus seven for the released decoder. It placed five at rank 1 versus six. Structure MRR@25 was 0.0415 versus 0.0424, with a paired difference of −0.00093 and a 95% bootstrap interval of [−0.0185, +0.0116]. The paired manifests confirm identical fingerprint inputs, formula hypotheses, and settings apart from the decoder checkpoint. [Inferred-formula decoder comparison](../spectrum_encoder_module/artifacts/casmi_decoder_loss/inferred_formula/scores.json)

On those same 144 molecules, fusing the released and adapted candidate lists raised MRR@25 from 0.0424 to 0.0461 and increased top-25 hits from seven to ten. The two runs each used eight draws per prompt. A denser fingerprint averaged 72.9 active bits per spectrum and scored 0.0216 on its own. Adding that run to the fusion increased top-25 hits to eleven and reduced MRR@25 to 0.0423. [Density and fusion scores](../spectrum_encoder_module/artifacts/casmi_decoder_loss/inferred_formula/density_fusion_scores.json)

With the true formula supplied to the same released decoder and 16 draws per molecule, predicted fingerprints recovered six exact structures out of 158 on a paired holdout. Fingerprints computed from the labeled structures recovered 144. This diagnostic measures how much the fingerprint condition limits recovery when the formula is already correct. [Paired fingerprint diagnostic](../spectrum_encoder_module/artifacts/casmi_decoder_loss/fingerprint_ceiling.json)
| MS-GPT throughput, oracle comparison, and compiler benchmarks | [Decoder benchmarks and profiling scripts](../spectrum_encoder_module/artifacts), [staged pipeline](../spectrum_encoder_module/full_pipeline.py), [compile benchmark](../spectrum_encoder_module/benchmark_mist_compile.py) | [Saved benchmark summaries](results), including run configuration and progress recovered from SQLite for runs without summary JSON |

Read the [encoder experiment instructions](../spectrum_encoder_module/README.md) for commands and prerequisites. The result snapshots use repository-relative paths where the original machine-specific workspace prefix could be removed. Where a run only logged submission checks, the report records output format and coverage on the example test data.

## Local data and regeneration

- Run fingerprint completion with `python -X utf8 -m spectrum_encoder_module.mist_fingerprint_completion --output <run-directory> --minutes 180`. Add `--smoke` with a separate output directory for a 256-update, 12-molecule check. The experiment projects a sparse partial Morgan fingerprint into MIST's summary token before spectral attention. It trains the projection on measured fragment hints and simulated incomplete fingerprints. The report shows a cutoff sweep and scores spectrum-only and conditioned fingerprints at the same validation-selected lower cutoff and MS-GPT draw budget. The oracle controls measure performance with clean supplied bits and performance on bits outside the supplied partial.
- Run the library bit-lock experiment with `python -X utf8 -m spectrum_encoder_module.library_bit_locks --output <run-directory> --massbank <MassBank-records.zip>`. Add `--smoke` and use a separate output directory for the 12-molecule decoder check. The runner uses the local COCONUT, PubChemLite and GNPS files by default. It excludes cohort identities from retrieval, fits and calibrates on disjoint molecules, and scores frozen MIST, catalog locks, and catalog plus measured-spectrum locks at the same MS-GPT draw budget. The output includes stage status, calibration precision and coverage, paired MRR@25 intervals, and per-molecule ranks.
- The official competition folder holds the one local copy of `train.parquet` and `test.parquet`. The project backup ZIP and the second extracted training file were redundant with the working tree and Git history.
- Trained weights, the latest retained run state, split rows, detailed prediction files, and evaluation databases live under the original ignored paths. The source bundle used by the historical Kaggle notebooks also stays local so its recorded hash remains usable.
- Rebuild the fine-tuning caches with `python -m spectrum_encoder_module.finetune_data --data <train.parquet> --output <fine-tune-run>`. This prepares the pilot and validation caches. The fine-tuning trainer rebuilds the training cache when it needs it.
- Rebuild raw train, validation, and test feature caches with `python -m spectrum_encoder_module.raw_spectra --data <train.parquet> --output <distill-run>`. Reuse the original split indices in that run's `splits/` directory.
- Rebuild native teacher inputs with `python -m spectrum_encoder_module.native_mist_data --data <train.parquet> --raw-cache <distill-run> --output <native-run>`. Afterward, rerun the command with `--teacher <native-run>/student.ckpt` to regenerate paired teacher probabilities and summaries. Run `python -m spectrum_encoder_module.hybrid_validation --data <train.parquet> --raw-cache <distill-run> --output <distill-run>/fallback_codebook` to rebuild the cached student validation predictions.
- Compiler caches warm up automatically when those backends run. Python bytecode regenerates on import. The failed and superseded recovery snapshots were removed from completed runs. Replaying the exact intermediate states of those abandoned runs would require their original snapshots.

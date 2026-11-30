# MIST fine-tuning and CASMI evaluation

Fine-tuned MIST scored **0.1083 MRR@25** versus **0.1099** for the released model on the same 5,000 held-out readings. The paired difference was **-0.0016** (95% paired bootstrap interval -0.0110 to +0.0077).

## Compatibility and mixed-adduct pilot

The adapter assigns singly charged [M-H]- fragments using the deprotonation mass correction. MIST's input projection gained one zero-initialized column. Existing weights were copied into their corresponding columns.

The compatibility checks recovered assigned fragments on 195 of 200 sampled [M-H]- spectra. The synthetic positive-adduct features matched, as did all 128 accepted positive spectra in the real parity sample. Initial positive fingerprint probabilities matched exactly on 24 spectra.

The pilot trained on 11,662 spectra in 9.4 seconds. At the same validation threshold of 0.3, mean fingerprint Tanimoto changed by +0.0206 on the original adducts and by +0.0562 on [M-H]-. The pilot encoded 98.7% of sampled [M-H]- rows.

## Training budget and checkpoint selection

The initial run stopped after about 80 minutes when the original MSG no-augmentation checkpoint failed a fingerprint-diversity check. The replacement pilot and run started from the official synthetic-augmented MSG checkpoint and used the time remaining from the original nine-hour budget. See INCIDENT.md for the diagnosis.

A later computer crash damaged the latest optimizer snapshot. Training resumed from the verified selected EMA weights at step 118,776, with a fresh optimizer and the original remaining training budget.

A seeded 40% sample selected 1,015,843 of 2,539,608 labeled rows. MIST used 786,107 after preprocessing, including 182,704 deprotonated spectra. The sampler excluded known evaluation and validation molecules before selecting training rows.

The timed loop ran for 7.650 hours, made 503,954 updates, and saw 32,252,851 examples across 41.03 passes. It used batch 64, fused AdamW, learning rate 1e-05, BF16 autocast, and EMA decay 0.9995. The checkpoint with the best balanced validation Tanimoto came from step 415,938 and used a fingerprint threshold of 0.3. Mean validation Tanimoto was 0.5342 on the original adducts and 0.5147 on [M-H]-.
The selected checkpoint produced 497 distinct positive-adduct and 502 distinct [M-H]- fingerprints in validation. Its probabilities differed in 100.0% of 21 validation pairs with the same molecular formula and adduct and different fragment observations.

| Training skip reason | Rows |
|---|---:|
| invalid peaks | 3,960 |
| no assigned fragments | 20,586 |
| unsupported adduct | 201,502 |
| unsupported formula | 3,688 |

## End-to-end evaluation

Both runs used the provided molecular formula and the same frozen MS-GPT checkpoint, with 25 sampling attempts per distinct fingerprint and formula pair. Each reading counted toward MRR@25, including encoder skips and empty candidate lists. Both reference and predicted SMILES used RDKit 2026.03.3 tautomer canonicalization and the first InChIKey block.

| Metric | Released MIST | Fine-tuned MIST |
|---|---:|---:|
| Hit@1 | 536 (10.7%) | 518 (10.4%) |
| Hit@5 | 567 (11.3%) | 569 (11.4%) |
| Hit@10 | 568 (11.4%) | 570 (11.4%) |
| Hit@25 | 568 (11.4%) | 570 (11.4%) |
| Encoder coverage | 59.5% | 77.8% |
| Readings with valid guesses | 59.4% | 77.5% |
| Encoder fingerprint Tanimoto | 0.4954 | 0.5467 |
| Decoder-eligible readings | 2,974 | 3,890 |
| Unique fingerprint and formula pairs decoded | 2,960 | 3,876 |
| Decoder calls saved by reuse | 14 | 14 |
| End-to-end evaluation time | 12.3 min | 17.9 min |

| Adduct | Readings | MRR@25 released → fine-tuned | Encoded released → fine-tuned |
|---|---:|---:|---:|
| [M+H]+ | 2,550 | 0.1829 → 0.1618 | 2,478 → 2,478 |
| [M-H]- | 933 | 0.0000 → 0.0989 | 0 → 916 |
| [2M+Na]+ | 386 | 0.0000 → 0.0000 | 0 → 0 |
| [M+Na]+ | 333 | 0.2248 → 0.0571 | 278 → 278 |
| [2M+H]+ | 202 | 0.0000 → 0.0000 | 0 → 0 |
| [M+CH2O2-H]- | 147 | 0.0000 → 0.0000 | 0 → 0 |
| [M+NH4]+ | 129 | 0.0329 → 0.0762 | 126 → 126 |
| [2M-H]- | 117 | 0.0000 → 0.0000 | 0 → 0 |
| [M-H2O+H]+ | 58 | 0.0172 → 0.1034 | 58 → 58 |
| [M+Cl]- | 52 | 0.0000 → 0.0000 | 0 → 0 |
| [M+K]+ | 31 | 0.0645 → 0.0323 | 29 → 29 |
| [M]+ | 26 | 0.0385 → 0.0385 | 5 → 5 |
| [M+C2H4O2-H]- | 12 | 0.0000 → 0.0000 | 0 → 0 |
| [M-2H2O+H]+ | 6 | 0.0000 → 0.0000 | 0 → 0 |
| [2M+Na-2H]- | 4 | 0.0000 → 0.0000 | 0 → 0 |
| [M+2H]2+ | 4 | 0.0000 → 0.0000 | 0 → 0 |
| [M-CH3]- | 2 | 0.0000 → 0.0000 | 0 → 0 |
| [2M+K]+ | 1 | 0.0000 → 0.0000 | 0 → 0 |
| [2M-H]+ | 1 | 0.0000 → 0.0000 | 0 → 0 |
| [M+2Na-H]+ | 1 | 0.0000 → 0.0000 | 0 → 0 |
| [M+C2H4N]+ | 1 | 0.0000 → 0.0000 | 0 → 0 |
| [M-2H]- | 1 | 0.0000 → 0.0000 | 0 → 0 |
| [M-H2O]+ | 1 | 0.0000 → 0.0000 | 0 → 0 |
| [M-H5O3]+ | 1 | 0.0000 → 0.0000 | 0 → 0 |
| [M]- | 1 | 0.0000 → 0.0000 | 0 → 0 |

The comparison captures the combined effect of new adduct support, MIST fine-tuning, and each arm's validation-calibrated threshold. Compounds were held out from this fine-tuning run. Overlap with the released models' pretraining corpora was unmeasured. Dimers and other unsupported adducts remain visible as zero-score readings.

The metric JSON files include the full rank distributions, encoder skip reasons, stage timings, and per-adduct counts. The SQLite files contain per-reading candidate links and scores.

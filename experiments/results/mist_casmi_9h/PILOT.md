# MIST compatibility and replacement pilot

The replacement pilot passed on the local RTX 4060 using the official synthetic-augmented MassSpecGym weights. The initial real-only checkpoint produced a constant fingerprint on the validation readings. See `INCIDENT.md` for the diagnosis and `noaug_first_attempt/` for the preserved initial run.

| Validation group | Usable readings | Before | After | Change | Distinct fingerprints after |
|---|---:|---:|---:|---:|---:|
| Original adducts | 498 | 0.4745 | 0.4952 | +0.0206 | 498 |
| `[M-H]-` | 506 | 0.3597 | 0.4159 | +0.0562 | 503 |

The comparison uses the same fingerprint threshold, 0.30. Fingerprint probabilities changed in all 21 validation pairs with the same molecular formula and adduct and different fragment observations. The largest per-bit change in a pair had a median of 0.9365.

## Adapter checks and coverage

The deprotonation mass correction matched four known ion masses. The independent coverage sample produced usable fragment assignments for 195 of 200 real `[M-H]-` spectra. Legacy feature tensors matched exactly across all seven released adducts, the ammonium alias, and 128 accepted real positive spectra. The 16 rejected positive checks retained their original skip reasons. Checkpoint migration adds one zero-initialized projection column and preserves the positions of existing learned weights.

The replacement pilot reused 11,662 usable spectra out of 15,000 selected training rows. Of the 2,783 selected `[M-H]-` spectra, it used 2,747 (98.7%). One pass took 9.37 seconds across 183 optimizer steps, with batch 64, fused AdamW at learning rate 0.00001, and BF16 autocast. Validation stayed separate by compound.

## Timed run

The 40% sample contains 1,015,843 selected rows. The cache contains 786,107 usable spectra, including 182,704 `[M-H]-` readings. The replacement run has 7 hours 39 minutes of the original nine-hour budget. Every candidate checkpoint must show fingerprint diversity and a response to fragment variation in validation. The supervisor selects by balanced validation Tanimoto and scores the selected checkpoint and the released augmented baseline on the same 5,000-reading test set using frozen MS-GPT.

The separate Inductor trial ran 1.12× as fast as eager after warm-up on the short shared-GPU benchmark. The single-threaded compiler startup took 102.74 seconds. Graph breaks remain in the formula embedder. The timed training runs in eager mode. See `compile_benchmark_single_worker.json` for the block timings.

[Official checkpoint release](https://zenodo.org/records/23303289)

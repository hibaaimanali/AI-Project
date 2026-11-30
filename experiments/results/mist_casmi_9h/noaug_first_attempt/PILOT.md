# MIST negative-ion compatibility and pilot

The pilot passed on the local RTX 4060. The expanded encoder admitted 2,747 of 2,783 sampled `[M-H]-` spectra (98.7%). On compound-held-out validation, mean fingerprint Tanimoto improved for both adduct groups.

| Validation group | Usable readings | Before | After | Change |
|---|---:|---:|---:|---:|
| Original adducts | 498 | 0.2004 | 0.2039 | +0.0035 |
| `[M-H]-` | 506 | 0.2080 | 0.2107 | +0.0027 |

Both comparisons use the same fingerprint threshold, 0.20. The negative-ion starting scores came from the migrated checkpoint with the new input column initialized to zero.

## Compatibility checks

- Four known ion masses matched the calculated masses using the −1.007276452 Da deprotonation correction. One independent, real-data sample produced usable fragment assignments for 195 of 200 `[M-H]-` spectra.
- Synthetic feature tensors matched exactly for all seven released adducts and the ammonium alias. All 128 usable real positive-ion spectra had identical tensors, and 16 skipped spectra retained their original skip reasons.
- Before fine-tuning, the migrated model reproduced positive-ion probabilities exactly on 24 tested spectra, including in a mixed batch. The input projection gained one column with 1,024 zero-initialized weights. The new weights received a nonzero gradient in backpropagation.

## Pilot settings

The pilot selected 15,000 rows from the training split and used 11,662. Training took 10.67 seconds over 183 updates and used a peak of 1.26 GiB of allocated CUDA memory. The batch size was 64. Fused AdamW used learning rate 0.00001, weight decay 0.000001, and gradient clipping at 5.0. Training used BF16 autocast with FP32 weights and loss.

The training split contains 1,015,843 selected rows, or 40% of the 2,539,608 labeled rows, before MIST preprocessing. Validation and test molecules were excluded before sampling. The test set contains 5,000 readings, each from a distinct canonical connectivity group. The pilot used validation fingerprints to assess learning. Its scores do not measure end-to-end structure recovery.

The nine-hour timed run will use the released weights as its starting point and select an EMA checkpoint using balanced validation Tanimoto. The supervisor will then score the same 5,000 test readings with the selected MIST checkpoint and the released baseline, using frozen MS-GPT in both runs.

## Optional compilation benchmark

With a single Inductor compiler thread, the warmed 20-step median improved from 2.260 seconds in eager mode to 2.016 seconds compiled, or 1.12×. The first compiled step took 102.74 seconds. The benchmark shared the RTX 4060 with the active job and used representative batch-64 spectra. The result measures this short workload under contention. The supervised nine-hour job continued with eager training.

The first attempt with two compiler threads failed because the compiler worker used Windows-incompatible `pass_fds`. The single-threaded attempt completed with graph breaks in the formula embedder. See `compile_benchmark_single_worker.json` for individual block times.

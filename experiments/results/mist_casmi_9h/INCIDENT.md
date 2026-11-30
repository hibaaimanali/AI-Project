# Constant fingerprints in the initial MIST run

The initial compatibility checks verified that the new adduct path preserved the released model’s behavior. The first pilot compared fingerprint Tanimoto against labels without checking whether the predictions changed across readings. The model improved its average Tanimoto enough to pass that gate by changing which common bits it predicted.

## What the diagnosis found

- On 96 validation readings with 96 distinct featurized spectra, both the released `mist_msg_noaug.ckpt` and the best checkpoint from the first training attempt produced one distinct fingerprint at each of the five tested thresholds from 0.075 to 0.30.
- At threshold 0.20, the released checkpoint gave every reading the same 32 active bits. The fine-tuned checkpoint gave every reading the same 28 active bits. The largest within-bit probability change across the 96 readings was about 0.000000119 in either case.
- Directly loading the released weights into upstream MIST, without the new adduct column, reproduced the collapse on 32 positive-only readings. Both unpadded single-spectrum and batched inference produced one distinct thresholded fingerprint.
- The local checkpoint SHA-256 matches the official release. Activation tracing showed the spectrum signal shrinking across successive attention layers to numerical noise. Resetting all four layers restored fingerprint diversity but produced about the same Tanimoto against the correct labels as against shuffled labels.

## Recovery

The initial job stopped around 01:14 PKT on November 18 after approximately 80 minutes. Its weights and resume state are preserved in `noaug_first_attempt/` for diagnosis. The next pilot uses the official MSG synthetic-augmented checkpoint as a candidate and checks both fingerprint diversity and probability changes between different spectra that share the same precursor formula and adduct. Every selectable checkpoint now has to pass those checks.

The remaining training budget is 7.65 hours. The replacement run reuses the same training, validation, and test partitions. The 5,000-reading test set is reserved for the final pipeline evaluation.

[Official checkpoint release](https://zenodo.org/records/23303289)

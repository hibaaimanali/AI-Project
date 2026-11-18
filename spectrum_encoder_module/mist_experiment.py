"""Supervise the local MIST run and score both checkpoints with frozen MS-GPT."""

import argparse
import ctypes
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import subprocess
import sys


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def set_stage(output, stage, **details):
    status = {"stage": stage, "local_time": datetime.now().astimezone().isoformat(), **details}
    write_text(output / "experiment_status.json", json.dumps(status, indent=2) + "\n")
    print(f"{status['local_time']} | {stage}", flush=True)


def run_stage(output, name, module, arguments):
    log = output / f"{name}.log"
    for attempt in (1, 2):
        set_stage(output, name, attempt=attempt, log=str(log))
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"\n{datetime.now().astimezone().isoformat()} | attempt {attempt}\n")
            stream.flush()
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "-u", "-m", module, *(str(argument) for argument in arguments)],
                stdout=stream, stderr=subprocess.STDOUT, check=False,
            )
        if result.returncode == 0:
            return
    raise RuntimeError(f"{name} failed twice (last exit code {result.returncode}). See {log}.")


def evaluate(args, arm, checkpoint, threshold):
    output = args.output
    summary = output / f"{arm}_metrics.json"
    command = [
        "--data", output / "test.parquet", "--checkpoint", checkpoint,
        "--database", output / f"{arm}.sqlite", "--summary", summary,
        "--expected-rows", 5000, "--threshold", threshold, "--samples", args.samples,
        "--decoder-batch-size", args.decoder_batch_size, "--ranking-workers", args.ranking_workers,
        "--generation", "cuda_graph_prefix",
    ]
    if arm == "baseline":
        command.append("--legacy-positive-only")
    run_stage(output, f"evaluation_{arm}", "spectrum_encoder_module.full_pipeline", command)
    result = read_json(summary)
    if (result["phase"], result["overall"]["scored_rows"], result["overall"]["canonical_labels"]) != (
        "done", 5000, 5000,
    ):
        raise RuntimeError(f"Incomplete 5,000-reading evaluation for {arm}")
    return result


def paired_interval(output):
    import numpy as np

    def scores(arm):
        path = (output / f"{arm}.sqlite").resolve()
        connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        try:
            return {
                index: json.loads(payload)["predicted"]["reciprocal_rank"]
                for index, payload in connection.execute("SELECT row_index, result FROM spectra ORDER BY row_index")
            }
        finally:
            connection.close()

    baseline, tuned = scores("baseline"), scores("finetuned")
    if baseline.keys() != tuned.keys() or len(tuned) != 5000:
        raise RuntimeError("Evaluation arms do not have the same 5,000 rows")
    difference = np.array([tuned[index] - baseline[index] for index in tuned])
    rng = np.random.default_rng(42)
    bootstraps = np.concatenate([
        difference[rng.integers(0, len(difference), size=(100, len(difference)))].mean(axis=1)
        for _ in range(50)
    ])
    return float(difference.mean()), np.percentile(bootstraps, [2.5, 97.5]).tolist()


def percentage(value):
    return f"{value:.1%}" if value is not None else "—"


def decimal(value):
    return f"{value:.4f}" if value is not None else "—"


def report(args, split, pilot, training, baseline, tuned):
    output = args.output
    before, after = baseline["overall"], tuned["overall"]
    delta, (lo, hi) = paired_interval(output)
    comparisons = {
        "delta_mrr_at_25": delta, "bootstrap_95_percent_interval": [lo, hi],
        "baseline_mrr_at_25": before["mrr_at_25"], "finetuned_mrr_at_25": after["mrr_at_25"],
    }
    write_text(output / "comparison.json", json.dumps(comparisons, indent=2) + "\n")
    validation = training["validation"]
    delta_pilot = pilot["same_threshold_deltas"]
    train_cache = training["train_cache"]
    items = [
        "# MIST fine-tuning and CASMI evaluation",
        "",
        f"Fine-tuned MIST scored **{after['mrr_at_25']:.4f} MRR@25** versus "
        f"**{before['mrr_at_25']:.4f}** for the released model on the same 5,000 held-out readings. "
        f"The paired difference was **{delta:+.4f}** (95% paired bootstrap interval {lo:+.4f} to {hi:+.4f}).",
        "",
        "## Compatibility and mixed-adduct pilot",
        "",
        "The adapter assigns singly charged [M-H]- fragments using the deprotonation mass correction. "
        "MIST's input projection gained one zero-initialized column. Existing weights were copied "
        "into their corresponding columns.",
        "",
        "The compatibility checks recovered assigned fragments on 195 of 200 sampled [M-H]- spectra. "
        "The synthetic positive-adduct features matched, as did all 128 accepted positive spectra in "
        "the real parity sample. Initial positive fingerprint probabilities matched exactly on 24 spectra.",
        "",
        f"The pilot trained on {pilot['pilot_cache']['usable_spectra']:,} spectra in {pilot['seconds']:.1f} seconds. "
        f"At the same validation threshold of {delta_pilot['threshold']}, mean fingerprint Tanimoto changed "
        f"by {delta_pilot['positive']:+.4f} on the original adducts and by "
        f"{delta_pilot['negative']:+.4f} on [M-H]-. "
        f"The pilot encoded {pilot['negative_coverage']:.1%} of sampled [M-H]- rows.",
        "",
        "## Training budget and checkpoint selection",
        "",
        *(["The initial run stopped after about 80 minutes when the original MSG no-augmentation "
           "checkpoint failed a fingerprint-diversity check. The replacement pilot and run started from "
           "the official synthetic-augmented MSG checkpoint and used the time remaining from the original "
           "nine-hour budget. See INCIDENT.md for the diagnosis.", ""]
          if (output / "INCIDENT.md").exists() else []),
        *(["A later computer crash damaged the latest optimizer snapshot. Training resumed from the "
           "verified selected EMA weights at step "
           f"{read_json(output / 'crash_recovery.json')['recovered_optimizer_step']:,}, with a fresh "
           "optimizer and the original remaining training budget.", ""]
          if (output / "crash_recovery.json").exists() else []),
        f"A seeded 40% sample selected {split['selected_train_rows']:,} of {split['source_rows']:,} "
        f"labeled rows. MIST used {train_cache['usable_spectra']:,} after preprocessing, including "
        f"{train_cache['usable_by_adduct'].get('[M-H]-', 0):,} deprotonated spectra. "
        f"The sampler excluded known evaluation and validation molecules before selecting training rows.",
        "",
        f"The timed loop ran for {training['training_seconds'] / 3600:.3f} hours, made "
        f"{training['optimizer_steps']:,} updates, and saw {training['spectrum_exposures']:,} "
        f"examples across {training['completed_passes']:.2f} passes. It used batch "
        f"{training['settings']['batch_size']}, fused AdamW, learning rate {training['settings']['learning_rate']:g}, "
        f"BF16 autocast, and EMA decay {training['settings']['ema_decay']}. The checkpoint with the best "
        f"balanced validation Tanimoto came from step {training['selected_optimizer_step']:,} and "
        f"used a fingerprint threshold of {validation['threshold']}. Mean validation Tanimoto was "
        f"{validation['original_adducts']['tanimoto']:.4f} on the original adducts and "
        f"{validation['negative_adduct']['tanimoto']:.4f} on [M-H]-.",
        f"The selected checkpoint produced {validation['original_adduct_patterns']['distinct']:,} distinct "
        f"positive-adduct and {validation['negative_adduct_patterns']['distinct']:,} distinct [M-H]- fingerprints "
        f"in validation. Its probabilities differed in "
        f"{validation['spectrum_response']['fraction_with_probability_change']:.1%} of "
        f"{validation['spectrum_response']['same_formula_and_adduct_pairs']} validation pairs with "
        f"the same molecular formula and adduct and different fragment observations.",
        "",
        "| Training skip reason | Rows |",
        "|---|---:|",
        *(f"| {reason.replace('_', ' ')} | {count:,} |"
          for reason, count in sorted(train_cache["skip_counts"].items()) if not reason.startswith("negative:")),
        "",
        "## End-to-end evaluation",
        "",
        f"Both runs used the provided molecular formula and the same frozen MS-GPT checkpoint, with "
        f"{args.samples} sampling attempts per distinct fingerprint and formula pair. Each reading counted "
        f"toward MRR@25, including encoder skips and empty candidate lists. Both reference and predicted "
        f"SMILES used RDKit 2026.03.3 tautomer canonicalization and the first InChIKey block.",
        "",
        "| Metric | Released MIST | Fine-tuned MIST |",
        "|---|---:|---:|",
    ]
    for k in (1, 5, 10, 25):
        items.append(f"| Hit@{k} | {before[f'hits_at_{k}']:,} ({before[f'hits_at_{k}'] / before['rows']:.1%}) | "
                     f"{after[f'hits_at_{k}']:,} ({after[f'hits_at_{k}'] / after['rows']:.1%}) |")
    items.extend([
        f"| Encoder coverage | {percentage(before['encoded_rate'])} | {percentage(after['encoded_rate'])} |",
        f"| Readings with valid guesses | {percentage(before['guess_coverage'])} | {percentage(after['guess_coverage'])} |",
        f"| Encoder fingerprint Tanimoto | {decimal(before['fingerprint'].get('tanimoto'))} | {decimal(after['fingerprint'].get('tanimoto'))} |",
        f"| Decoder-eligible readings | {before['decoder_eligible']:,} | {after['decoder_eligible']:,} |",
        f"| Unique fingerprint and formula pairs decoded | {baseline['unique_decoder_inputs']:,} | {tuned['unique_decoder_inputs']:,} |",
        f"| Decoder calls saved by reuse | {baseline['decoder_calls_avoided']:,} | {tuned['decoder_calls_avoided']:,} |",
        f"| End-to-end evaluation time | {baseline['elapsed_seconds'] / 60:.1f} min | {tuned['elapsed_seconds'] / 60:.1f} min |",
        "",
        "| Adduct | Readings | MRR@25 released → fine-tuned | Encoded released → fine-tuned |",
        "|---|---:|---:|---:|",
    ])
    for adduct, metrics in sorted(tuned["by_adduct"].items(), key=lambda item: -item[1]["rows"]):
        base = baseline["by_adduct"][adduct]
        items.append(f"| {adduct} | {metrics['rows']:,} | {decimal(base['mrr_at_25'])} → "
                     f"{decimal(metrics['mrr_at_25'])} | {base['encoded']:,} → {metrics['encoded']:,} |")
    items.extend([
        "",
        "The comparison captures the combined effect of new adduct support, MIST fine-tuning, and "
        "each arm's validation-calibrated threshold. Compounds were held out from this fine-tuning run. "
        "Overlap with the released models' pretraining corpora was unmeasured. Dimers and other "
        "unsupported adducts remain visible as zero-score readings.",
        "",
        "The metric JSON files include the full rank distributions, encoder skip reasons, stage timings, "
        "and per-adduct counts. The SQLite files contain per-reading candidate links and scores.",
        "",
    ])
    write_text(output / "REPORT.md", "\n".join(items))


def run(args):
    output = args.output
    pilot = read_json(output / "pilot_report.json")
    if not pilot["passed"]:
        raise RuntimeError("The mixed-adduct pilot must pass before starting full training")
    training_report = output / "training_report.json"
    if not training_report.exists():
        run_stage(output, "training", "spectrum_encoder_module.finetune_mist", [
            "full", "--data", args.data, "--output", output, "--checkpoint", args.checkpoint,
            "--workers", args.workers, "--batch-size", args.batch_size, "--hours", args.hours,
        ])
    training = read_json(training_report)
    checkpoint = Path(training["checkpoint"])
    if training["stage"] != "checkpoint_ready" or not checkpoint.is_file():
        raise RuntimeError("Training finished without a usable checkpoint")
    tuned = evaluate(args, "finetuned", checkpoint, training["validation"]["threshold"])
    baseline = evaluate(args, "baseline", args.checkpoint, pilot["before"]["original_adduct_only_threshold"])
    report(args, read_json(output / "split.json"), pilot, training, baseline, tuned)
    set_stage(output, "complete", report=str(output / "REPORT.md"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("mist_msg_noaug.ckpt"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hours", type=float, default=9)
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--decoder-batch-size", type=int, default=8)
    parser.add_argument("--ranking-workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    kernel = ctypes.windll.kernel32 if sys.platform == "win32" else None
    if kernel is not None:
        kernel.SetThreadExecutionState(0x80000001)
    try:
        run(args)
    except Exception as error:
        set_stage(args.output, "failed", error=str(error))
        raise
    finally:
        if kernel is not None:
            kernel.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()

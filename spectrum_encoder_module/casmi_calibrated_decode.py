"""Rerun the original 2,609-spectrum MS-GPT comparison with calibrated queries."""

import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import torch

from .casmi_fragment_decode import score
from .casmi_fragment_mist import Spectra, build_model
from .casmi_formula import format_formula, parse_formula
from .casmi_library_benchmark import ARTIFACTS, CACHE, DATA
from .casmi_scoring import connectivity_key
from .casmi_submission import MODEL_DIR, _decode, _insert_prompts, _sha, _state
from .finetune_data import FORMULA_COLUMN, LABEL, _project_rows, write_json
from .full_pipeline import _load_decoder
from .wide_native_lock import run_lock


DENSITY_RATIOS = (0.95, 1.0, 1.5)
DRAWS = (5, 6, 5)


@torch.inference_mode()
def predict(model, data, positions, baseline_threshold=None):
    for start in range(0, len(positions), 16):
        batch = data.batch(positions[start:start + 16], 'cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fingerprint, _, _, _ = model(batch['inputs'], batch['counts'], batch['features'])
        # Reproduce the baseline comparison in the model output's original precision.
        baseline = (np.packbits((fingerprint > baseline_threshold).cpu().numpy(), axis=1)
                    if baseline_threshold is not None else None)
        yield fingerprint.float().cpu().numpy(), baseline


def calibration(model, validation):
    probabilities = np.concatenate([probs for probs, _ in predict(model, validation, np.arange(len(validation)))])
    target_density = float(np.unpackbits(validation.data['spectra']['target'], axis=1).sum(axis=1).mean())
    thresholds, densities = [], []
    if not np.isfinite(probabilities).all():
        raise ValueError('Calibration probabilities contain nonfinite values')
    # Match the closest attainable density with the strict > comparison used by the baseline.
    values, counts = np.unique(probabilities, return_counts=True)
    densities_above = (probabilities.size - counts.cumsum()) / len(validation)
    for ratio in DENSITY_RATIOS:
        index = int(np.argmin(abs(densities_above - ratio * target_density)))
        thresholds.append(float(values[index]))
        densities.append(float(densities_above[index]))
    return dict(spectra=len(validation), mean_true_active_bits=target_density,
                density_ratios=DENSITY_RATIOS, thresholds=thresholds, mean_query_active_bits=densities)


def cohort(run, smoke):
    baseline = run / 'msgpt'
    saved = json.loads((baseline / 'prompts.json').read_text())
    with (baseline / 'partial' / 'structure_ranks.csv').open(newline='', encoding='utf-8') as stream:
        indices = np.array([int(row['source_row']) for row in csv.DictReader(stream)])
    if len(indices) != 2609 or len(np.unique(indices)) != 2609:
        raise ValueError('Expected the original 2,609-spectrum comparison cohort')
    indices = indices[:8] if smoke else indices
    all_indices = np.array(saved['source_rows'])
    test_indices = np.load(run / 'data' / 'test' / 'source_rows.npy', allow_pickle=False)
    positions = np.searchsorted(all_indices, indices)
    if (not np.array_equal(all_indices, test_indices) or np.any(positions >= len(all_indices))
            or not np.array_equal(all_indices[positions], indices) or np.any(np.diff(indices) <= 0)):
        raise ValueError('Original scores, prompts, and model inputs refer to different spectra')
    original = np.load(baseline / 'fingerprints.npy', allow_pickle=False)[positions]
    return saved, indices, positions, original


def prepare(run, output, settings, positions, original):
    metadata = output / 'query_settings.json'
    queries_path = output / 'queries.npy'
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved['settings'] != settings or saved['queries_sha'] != _sha(queries_path):
            raise ValueError('Cached calibrated queries belong to another run')
        return np.load(queries_path, allow_pickle=False), saved['calibration']

    adducts = json.loads((CACHE / 'data.json').read_text())['adducts']
    model, _ = build_model(adducts)
    checkpoint = torch.load(run / 'selected.ckpt', map_location='cpu', mmap=True, weights_only=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    original_threshold = checkpoint['fingerprint_threshold']
    del checkpoint
    model.to('cuda').eval()
    calibration_path = output.parent / f"calibration_{settings['checkpoint_sha'][:12]}.json"
    calibration_inputs = dict(checkpoint_sha=settings['checkpoint_sha'], density_ratios=list(DENSITY_RATIOS),
                              spectra_sha=_sha(run / 'data' / 'validation' / 'spectra.npy'))
    if calibration_path.exists():
        cached = json.loads(calibration_path.read_text())
        if cached['inputs'] != calibration_inputs:
            raise ValueError('Cached thresholds refer to different calibration inputs')
        calibrated = cached['calibration']
    else:
        validation = Spectra(run / 'data' / 'validation', adducts)
        calibrated = calibration(model, validation)
        write_json(calibration_path, dict(inputs=calibration_inputs, calibration=calibrated))
    print(f"Calibrated on {calibrated['spectra']:,} spectra | thresholds {calibrated['thresholds']}", flush=True)
    test = Spectra(run / 'data' / 'test', adducts)
    # Replay the same batches as the baseline, including the rest of the final batch.
    batch_positions = np.unique(positions // 16)
    replay = (batch_positions[:, None] * 16 + np.arange(16)).ravel()
    replay = replay[replay < len(test)]
    predicted = list(predict(model, test, replay, original_threshold))
    selection = np.searchsorted(replay, positions)
    probabilities = np.concatenate([probs for probs, _ in predicted])[selection]
    replayed = np.concatenate([baseline for _, baseline in predicted])[selection]
    mismatched = np.any(replayed != original, axis=1).sum()
    if mismatched:
        raise ValueError(f'Replayed MIST output differs from the original fingerprints on {mismatched:,} spectra')
    queries = np.array([np.packbits(probabilities > t, axis=1) for t in calibrated['thresholds']])
    np.save(queries_path, queries, allow_pickle=False)
    write_json(metadata, dict(settings=settings, calibration=calibrated, queries_sha=_sha(queries_path)))
    return queries, calibrated


def coverage(db, rows):
    totals = dict(true_formula_prompted=0, true_formula_generated_from_matching_prompt=0,
                  exact_structure_generated=0)
    for index, row in enumerate(rows):
        reference = connectivity_key(row[LABEL])
        elements = parse_formula(row[FORMULA_COLUMN])
        formula = format_formula(elements) if elements else None
        prompted = formula_hit = exact_hit = False
        prompts = db.execute('SELECT d.formula, d.candidates FROM prompts p '
                             'JOIN decoder_inputs d ON d.id = p.input_id WHERE p.molecule_id = ?', (index,))
        for target, serialized in prompts:
            candidates = json.loads(serialized)
            if target == formula:
                prompted = True
                formula_hit |= any(candidate['formula'] == formula for candidate in candidates)
            exact_hit |= any(candidate.get('competition_key') == reference for candidate in candidates)
        totals['true_formula_prompted'] += prompted
        totals['true_formula_generated_from_matching_prompt'] += formula_hit
        totals['exact_structure_generated'] += exact_hit
    return totals


def run_decoder(run, output, smoke):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    saved, indices, positions, original = cohort(run, smoke)
    seeds = [saved['settings']['seed'] + 2**20 * group for group in range(len(DRAWS))]
    settings = {**saved['settings'], 'source_rows': indices.tolist(), 'density_ratios': list(DENSITY_RATIOS),
                'draws_per_query': list(DRAWS), 'decoder_sha': _sha(MODEL_DIR / 'ms_gpt_mlm.pt'),
                'baseline_prompts_sha': _sha(run / 'msgpt' / 'prompts.json'), 'query_seeds': seeds}
    if settings['samples'] != sum(DRAWS) or settings['checkpoint_sha'] != _sha(run / 'selected.ckpt'):
        raise ValueError('Sampling budget or MIST checkpoint differs from the baseline')
    queries, calibrated = prepare(run, output, settings, positions, original)
    hypotheses = [saved['hypotheses'][index] for index in positions]
    print(f"Selected {len(indices):,} original spectra | {sum(DRAWS)} draws per formula", flush=True)
    decoder = None
    inputs, links, counts = [], [], []
    with closing(sqlite3.connect(':memory:', uri=True)) as pooled:
        for group, (query, draws) in enumerate(zip(queries, DRAWS, strict=True)):
            path = output / f'query_{group + 1}.sqlite'
            print(f'Query {group + 1}/{len(DRAWS)} | {draws} draws per formula', flush=True)
            settings_hash = _sha(output / 'query_settings.json')
            with closing(sqlite3.connect(path)) as db:
                with db:
                    _state(db, dict(query=group, settings_sha=settings_hash))
                    for i, (item, packed) in enumerate(zip(hypotheses, query, strict=True)):
                        formulas = [candidate['formula'] for candidate in item['formula_candidates']]
                        _insert_prompts(db, i, formulas, [packed.tobytes()])
                if db.execute('SELECT 1 FROM decoder_inputs WHERE candidates IS NULL LIMIT 1').fetchone():
                    if decoder is None:
                        config = dict(device='cuda', compile_backend='eager', generation='cuda_graph_prefix')
                        decoder = _load_decoder(config, settings['batch_size'])
                    args = SimpleNamespace(batch_size=settings['batch_size'], workers=settings['workers'],
                                           samples=draws, seed=seeds[group])
                    _decode(db, args, decoder)
                total, done = db.execute('SELECT COUNT(*), COUNT(candidates) FROM decoder_inputs').fetchone()
                if total != done:
                    raise RuntimeError('Incomplete MS-GPT query group')
                counts.append(total)
            name = f'query_{group + 1}'
            pooled.execute(f'ATTACH DATABASE ? AS {name}', (path.as_uri() + '?mode=ro',))
            # Interleave the three query IDs without collisions, even when their bits are identical.
            inputs.append(f'SELECT id * 3 + {group} AS id, formula, candidates FROM {name}.decoder_inputs')
            links.append(f'SELECT molecule_id, input_id * 3 + {group} AS input_id FROM {name}.prompts')
        pooled.execute('CREATE TABLE decoder_inputs AS ' + ' UNION ALL '.join(inputs))
        pooled.execute('CREATE TABLE prompts AS ' + ' UNION ALL '.join(links))
        pooled.execute('CREATE UNIQUE INDEX inputs_by_id ON decoder_inputs(id)')
        pooled.execute('CREATE INDEX prompts_by_molecule ON prompts(molecule_id)')
        misses = set(np.load(run / 'data' / 'catalogue_misses.npy', allow_pickle=False))
        rows = [row for batch in _project_rows(DATA, indices, [LABEL, FORMULA_COLUMN]) for row in batch.to_pylist()]
        scores = score(pooled, output, rows, indices, hypotheses, original, misses)
        diagnostics = coverage(pooled, rows)
    report = dict(settings={key: value for key, value in settings.items() if key != 'source_rows'},
                  calibration=calibrated, unique_prompts_per_query=counts, scores=scores, coverage=diagnostics)
    write_json(output / 'structure_scores.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ARTIFACTS / 'casmi_fragment_mist_full_12h')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    with run_lock(output / 'decode.lock'):
        run_decoder(args.run.resolve(), output, args.smoke)


if __name__ == '__main__':
    main()

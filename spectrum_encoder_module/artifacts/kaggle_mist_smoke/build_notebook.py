"""Bundle the local smoke script and MIST sources into a private Kaggle notebook."""

import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UPSTREAM = HERE.parent / 'mist-upstream'
OUTPUT = HERE / 'kernel'


def cell(source):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': source.splitlines(keepends=True)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--large-batches', action='store_true')
    parser.add_argument('--cycle', choices=('rehearsal', 'full', 'cache', 'verify', 'continuation'))
    parser.add_argument('--rehearsal-seconds', type=int, default=3600)
    parser.add_argument('--rehearsal-distill-seconds', type=int, default=900)
    args = parser.parse_args()
    payload = torch.load(HERE.parent / 'mist_native_wide_10h' / 'selected.ckpt', map_location='cpu',
                         weights_only=True, mmap=True)
    config = {'backbone': payload['backbone_config'], 'ranks': payload['residual_width']}
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ('__init__.py', 'native_mist.py', 'mist_encoder.py', 'shared_linear.py', 'data.py', 'wide_native_model.py'):
            path = Path('spectrum_encoder_module') / name
            archive.write(ROOT / path, path.as_posix())
        archive.write(ROOT / 'SMILES_decoder_module/fingerprint.py', 'SMILES_decoder_module/fingerprint.py')
        for path in sorted((UPSTREAM / 'src/mist').rglob('*.py')):
            archive.write(path, path.relative_to(UPSTREAM / 'src').as_posix())
        for path in [UPSTREAM / 'LICENSE.md', UPSTREAM / 'NOTICE.md', *sorted((UPSTREAM / 'LICENSES').glob('*.txt'))]:
            archive.write(path, 'mist-notices/' + path.name)
        archive.write(HERE / 'train_smoke.py', 'train_smoke.py')
        archive.writestr('model_config.json', json.dumps(config))
        if args.cycle:
            for name in ('finetune_data.py', 'encoder_validation.py', 'metrics.py'):
                path = Path('spectrum_encoder_module') / name
                archive.write(ROOT / path, path.as_posix())
            for name in ('rehearse_data.py', 'rehearse_train.py'):
                archive.write(HERE / name, name)
            splits = HERE.parent / 'mist_distill_expand' / 'splits'
            split = json.loads((splits / 'split.json').read_text())
            manifest = {key: split[key] for key in ('bytes', 'source_rows', 'train', 'validation')}
            mask = np.zeros(manifest['source_rows'], dtype=np.uint8)
            mask[np.load(splits / 'train_rows.npy', allow_pickle=False)] = 1
            archive.writestr('original_split.json', json.dumps(manifest))
            archive.writestr('train-membership.bin', np.packbits(mask).tobytes())
            archive.write(splits / 'validation_rows.npy', 'validation_rows.npy')
    encoded = base64.b64encode(bundle.getvalue()).decode()
    fragments = '\n'.join(repr(encoded[i:i+96]) for i in range(0, len(encoded), 96))
    setup = '''import base64, io, os, subprocess, sys, zipfile
from pathlib import Path
import importlib.util
import torch

root = Path('/kaggle/working/mist_smoke_source')
root.mkdir(exist_ok=True)
encoded = (
''' + fragments + '''
)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as archive:
    archive.extractall(root)
if importlib.util.find_spec('rdkit') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True, timeout=180)
print('MIST_RUNTIME', torch.__version__, torch.version.cuda, torch.cuda.device_count(), flush=True)
assert torch.cuda.device_count() == 2
env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
'''
    compile_probe = '''probe = r"""
import json, traceback
import torch
from spectrum_encoder_module.native_mist import ZeroResidual

try:
    torch.manual_seed(31)
    block = ZeroResidual(1024, 1024, 2098).cuda()
    with torch.no_grad():
        torch.nn.init.normal_(block[-1].weight, std=0.01)
    x = torch.randn(128, 16, 1024, device='cuda', requires_grad=True)
    def run(fn):
        with torch.autocast('cuda', dtype=torch.float16):
            value = fn(x)
        grads = torch.autograd.grad(value.float().square().mean(), (x, *block.parameters()))
        return value.detach(), grads
    eager, expected = run(block)
    compiled, computed = run(torch.compile(block, backend='inductor', dynamic=False))
    torch.testing.assert_close(compiled, eager, rtol=0.025, atol=0.004)
    for actual, reference in zip(computed, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0.08, atol=0.00002)
    result = {'status': 'passed', 'max_output_delta': float((compiled - eager).abs().max())}
except Exception as error:
    result = {'status': 'failed', 'error': type(error).__name__, 'message': str(error)[:1000]}
    traceback.print_exc(limit=4)
print('MIST_COMPILE_RESULT ' + json.dumps(result), flush=True)
with open('/kaggle/working/mist-compile-result.json', 'w') as stream:
    json.dump(result, stream)
"""
(root / 'probe.py').write_text(probe)
try:
    subprocess.run([sys.executable, 'probe.py'], cwd=root, env=env, check=False, timeout=150)
except subprocess.TimeoutExpired:
    Path('/kaggle/working/mist-compile-result.json').write_text('{"status":"timeout"}')
    print('MIST_COMPILE_RESULT timeout', flush=True)
'''
    run = '''cases = (
    [sys.executable, 'train_smoke.py'],
    [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2', 'train_smoke.py'],
)
codes = []
for command in cases:
    result = subprocess.run(command, cwd=root, env=env, check=False, timeout=450)
    codes.append(result.returncode)
print('MIST_SMOKE_EXIT_CODES', codes, flush=True)
assert codes == [0, 0], codes
'''
    if args.large_batches:
        run = '''codes = {}
for batch in (512, 1024, 2048):
    print('MIST_SMOKE_START', batch, flush=True)
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2', 'train_smoke.py']
    try:
        completed = subprocess.run(command, cwd=root, env=dict(env, MIST_SMOKE_GLOBAL_BATCH=str(batch)),
                                   check=False, timeout=300)
        codes[batch] = completed.returncode
    except subprocess.TimeoutExpired:
        codes[batch] = 'timeout'
print('MIST_SMOKE_BATCH_EXIT_CODES', codes, flush=True)
Path('/kaggle/working/mist-batch-exit-codes.json').write_text(__import__('json').dumps(codes))
assert all(code == 0 for code in codes.values()), codes
'''
    cells = [cell(setup), cell(run)] if args.large_batches else [cell(setup), cell(compile_probe), cell(run)]
    if args.cycle:
        setup = 'import time\nnotebook_started = time.time()\n' + setup
        cycle_run = (f'rehearsal = {args.cycle == "rehearsal"!r}\n'
                     f'rehearsal_seconds = {args.rehearsal_seconds}\n'
                     f'rehearsal_distill_seconds = {args.rehearsal_distill_seconds}\n') + '''from hashlib import sha256

input_root = Path('/kaggle/input')
sources = [path for path in input_root.rglob('train.parquet')
           if path.stat().st_size == 3033286496]
checkpoints = list(input_root.rglob('selected.ckpt'))
assert len(sources) == 1 and len(checkpoints) == 1, (sources, checkpoints)
with checkpoints[0].open('rb') as stream:
    import hashlib
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
assert digest == 'c3a385574c8a5e0a1f794f51533ed5900154ce30a22cc7bea42e8795cc22cf2b', digest
prep = [sys.executable, 'rehearse_data.py', str(sources[0])]
train = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
         'rehearse_train.py', str(checkpoints[0])]
if rehearsal:
    prep += ['--rehearsal']
    train += ['--rehearsal-start', str(notebook_started), '--rehearsal-seconds', str(rehearsal_seconds),
              '--rehearsal-distill-seconds', str(rehearsal_distill_seconds)]
subprocess.run(prep, cwd=root, env=env, check=True, timeout=600 if rehearsal else 2400)
subprocess.run(train, cwd=root, env=env, check=True,
               timeout=(rehearsal_seconds - (time.time() - notebook_started)) if rehearsal else 36300)
'''
        cells = [cell(setup), cell(cycle_run)]
        if args.cycle == 'cache':
            setup = setup.replace('assert torch.cuda.device_count() == 2\n', '')
            cache_run = '''sources = [path for path in Path('/kaggle/input').rglob('train.parquet')
           if path.stat().st_size == 3033286496]
assert len(sources) == 1, sources
subprocess.run([sys.executable, 'rehearse_data.py', str(sources[0])], cwd=root, env=env,
               check=True, timeout=2400)
for name in ('train.npy', 'validation.npy'):
    (root / name).replace(Path('/kaggle/working') / name)
print('MIST_FULL_CACHE_COMPLETE', flush=True)
'''
            cells = [cell(setup), cell(cache_run)]
        elif args.cycle in ('full', 'verify', 'continuation'):
            full_run = '''import hashlib

input_root = Path('/kaggle/input')
checkpoints = list(input_root.rglob('selected.ckpt'))
assert len(checkpoints) == 1, checkpoints
with checkpoints[0].open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
assert digest == 'c3a385574c8a5e0a1f794f51533ed5900154ce30a22cc7bea42e8795cc22cf2b', digest
import numpy as np
for name, count in (('train.npy', 2265688), ('validation.npy', 8192)):
    found = list(input_root.rglob(name))
    assert len(found) == 1, (name, found)
    assert len(np.load(found[0], mmap_mode='r', allow_pickle=False)) == count, found[0]
    (root / name).symlink_to(found[0])
command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
           'rehearse_train.py', str(checkpoints[0])]
subprocess.run(command, cwd=root, env=env, check=True, timeout=36300)
'''
            if args.cycle == 'continuation':
                full_run = full_run.replace("rglob('selected.ckpt')", "rglob('recursive_mist.ckpt')")
                full_run = full_run.replace('c3a385574c8a5e0a1f794f51533ed5900154ce30a22cc7bea42e8795cc22cf2b',
                                            '2e59c6b8e7c1503f802903ba68bc0c4176318bfa45262e71c084417c7acdd500')
                full_run = full_run.replace(
                    "'rehearse_train.py', str(checkpoints[0])]",
                    "'rehearse_train.py', str(checkpoints[0]), '--continuation-seconds', '18000', "
                    "'--loss', 'soft-tanimoto']")
                full_run = full_run.replace('timeout=36300', 'timeout=18900')
            if args.cycle == 'verify':
                setup = setup.replace('assert torch.cuda.device_count() == 2\n', '')
                full_run = full_run[:full_run.index('command = ')] + '''
print('MIST_FULL_INPUTS_VERIFIED', digest, [(name, (root / name).stat().st_size)
                                          for name in ('train.npy', 'validation.npy')], flush=True)
'''
            cells = [cell(setup), cell(full_run)]
    notebook = {'cells': cells, 'nbformat': 4, 'nbformat_minor': 4,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}}}
    metadata = {'id': 'strictsphagetti/mist-dual-t4-smoke', 'title': 'MIST Dual T4 Smoke',
                'code_file': 'mist_dual_t4_smoke.ipynb', 'language': 'python', 'kernel_type': 'notebook',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True, 'enable_tpu': False,
                'machine_shape': 'NvidiaTeslaT4', 'dataset_sources': [], 'competition_sources': [], 'kernel_sources': []}
    output = OUTPUT
    if args.cycle:
        title = {'rehearsal': 'MIST Cycle Rehearsal', 'full': 'MIST Four Cycle Experiment',
                 'cache': 'MIST Cycle Data Cache', 'verify': 'MIST Full Inputs Check',
                 'continuation': 'Recursive MIST DDP Continuation'}[args.cycle]
        metadata.update(id='strictsphagetti/' + title.lower().replace(' ', '-'), title=title,
                        dataset_sources=['strictsphagetti/mist-wide-rehearsal-checkpoint'],
                        competition_sources=['enveda-casmi26-molecule-id-mass-spectra'])
        if args.cycle == 'cache':
            metadata.update(enable_gpu=False, dataset_sources=[])
            del metadata['machine_shape']
        if args.cycle in ('full', 'verify', 'continuation'):
            metadata.update(kernel_sources=['strictsphagetti/mist-cycle-data-cache'])
        if args.cycle == 'continuation':
            metadata.update(dataset_sources=['strictsphagetti/casmi-recursive-mist-assets'])
        if args.cycle == 'verify':
            metadata.update(enable_gpu=False)
            del metadata['machine_shape']
        output = HERE / args.cycle
    output.mkdir(exist_ok=True)
    (output / 'mist_dual_t4_smoke.ipynb').write_text(json.dumps(notebook), encoding='utf-8')
    (output / 'kernel-metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    print('Notebook includes source and model configuration only. Bundle bytes:', len(bundle.getvalue()))


if __name__ == '__main__':
    main()

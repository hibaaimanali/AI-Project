"""Stage verified MIST and MS-GPT assets and the offline CASMI notebooks."""

import base64
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = 'strictsphagetti'
ASSETS = 'casmi-recursive-mist-assets'
WHEELS = 'casmi-offline-wheels'
COMPETITION = 'enveda-casmi26-molecule-id-mass-spectra'
CONTINUATION = 'recursive-mist-ddp-continuation'


def checksum(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def notebook(folder, slug, title, source, *, gpu=False, online=False, datasets=(), upstream=(), competition=False):
    folder.mkdir(exist_ok=True)
    code = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                       'source': source.splitlines(keepends=True)}], 'nbformat': 4, 'nbformat_minor': 4,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'name': 'python3', 'language': 'python'},
                         'language_info': {'name': 'python'}}}
    meta = {'id': f'{OWNER}/{slug}', 'title': title, 'code_file': 'pipeline.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': gpu, 'enable_internet': online,
            'dataset_sources': list(datasets), 'kernel_sources': list(upstream),
            'competition_sources': [COMPETITION] if competition else []}
    if gpu:
        meta['machine_shape'] = 'NvidiaTeslaT4'
    (folder / 'pipeline.ipynb').write_text(json.dumps(code), encoding='utf-8')
    (folder / 'kernel-metadata.json').write_text(json.dumps(meta), encoding='utf-8')


def wheels():
    source = '''import json
from pathlib import Path
import subprocess
import sys

working = Path('/kaggle/working')
wheelhouse = working / 'wheels'
wheelhouse.mkdir(exist_ok=True)
report = Path('/tmp/casmi-pip-report.json')
requirements = ['rdkit==2026.3.3', 'transformers==4.57.6', 'safe-mol==0.1.14',
                'peft==0.19.1', 'omegaconf==2.3.0', 'datamol==0.12.5', 'selfies==2.2.0']
pip = [sys.executable, '-m', 'pip']
subprocess.run(pip + ['install', '--dry-run', '--report', str(report), *requirements], check=True)
plan = json.loads(report.read_text())
resolved = {item['metadata']['name'].lower(): item['metadata']['version'] for item in plan['install']}
resolved.update(item.split('==', 1) for item in requirements)
assert not any(name == 'torch' or name.startswith('nvidia-') for name in resolved), resolved
locked = [f'{name}=={version}' for name, version in sorted(resolved.items())]
subprocess.run(pip + ['wheel', '--no-deps', '--wheel-dir', str(wheelhouse), *locked], check=True)
(wheelhouse / 'casmi-wheel-lock.txt').write_text('\\n'.join(locked) + '\\n')
print('CASMI_WHEELS_READY', sys.version, locked, flush=True)
'''
    notebook(HERE / 'wheel_job', WHEELS, 'CASMI Offline Wheels', source, online=True)


def assets():
    folder = HERE / 'asset_upload'
    folder.mkdir(exist_ok=True)
    local_decoder = ROOT / 'SMILES_decoder_module'
    weights = {'recursive_mist.ckpt': HERE / 'selected.ckpt', 'ms_gpt_mlm.pt': local_decoder / 'MS-GPT/ms_gpt_mlm.pt'}
    for name, source in weights.items():
        target = folder / name
        if not target.exists():
            os.link(source, target)
    with zipfile.ZipFile(folder / 'casmi_source_bundle.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        paths = list((ROOT / 'spectrum_encoder_module').glob('*.py')) + list(local_decoder.glob('*.py'))
        paths += [local_decoder / p for p in ('requirements.txt', 'MS-GPT/mlm_pretraining.yaml',
                                               '.tokenizer/tokenizer.json', '.upstream/LICENSE')]
        paths += sorted((local_decoder / '.upstream/src/ms_gpt').rglob('*.py'))
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
        mist = ROOT / 'spectrum_encoder_module/artifacts/mist-upstream'
        for path in sorted((mist / 'src/mist').rglob('*.py')):
            archive.write(path, path.relative_to(mist / 'src').as_posix())
        for path in [mist / 'LICENSE.md', mist / 'NOTICE.md', *sorted((mist / 'LICENSES').glob('*.txt'))]:
            archive.write(path, 'mist-notices/' + path.name)
    values = {name: checksum(folder / name) for name in (*weights, 'casmi_source_bundle.zip')}
    (folder / 'casmi-recursive-sha256.json').write_text(json.dumps(values), encoding='utf-8')
    metadata = {'id': f'{OWNER}/{ASSETS}', 'title': 'CASMI Recursive MIST Assets',
                'subtitle': 'Verified recursive MIST and upstream MS-GPT inference assets',
                'description': 'Private competition notebook inputs. Project MIST weights trained on official competition data. '
                               'MS-GPT source and checkpoint from the VIKI623 MS-GPT release. Upstream license files included.',
                'licenses': [{'name': 'other'}]}
    (folder / 'dataset-metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    print(values)


def submission(preflight=False, hybrid=False, soft_tanimoto=False):
    with zipfile.ZipFile(HERE / 'asset_upload/casmi_source_bundle.zip') as archive:
        source_hashes = {name: sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    overlay = {f'spectrum_encoder_module/{name}': base64.b64encode(
        (ROOT / 'spectrum_encoder_module' / name).read_bytes()).decode()
        for name in ('casmi_submission.py', 'casmi_formula.py', 'casmi_library.py')}
    source = f'expected_sources = {source_hashes!r}\noverlay = {overlay!r}\n' + '''import base64
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

inputs = Path('/kaggle/input')
working = Path('/kaggle/working')
def mounted(name):
    matches = list(inputs.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f'Expected one mounted {name}, got {matches}')
    return matches[0]

data = mounted('test.parquet').parent
assets = mounted('casmi-recursive-sha256.json').parent
lock = mounted('casmi-wheel-lock.txt')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--find-links',
                str(lock.parent), '-r', str(lock)], check=True)
for name, expected in json.loads((assets / 'casmi-recursive-sha256.json').read_text()).items():
    if name == 'casmi_source_bundle.zip':
        continue
    with (assets / name).open('rb') as stream:
        observed = file_digest(stream, 'sha256').hexdigest()
    if observed != expected:
        raise RuntimeError(f'Checksum mismatch for {name}')
source = Path('/tmp/casmi_recursive_source')
source_mount = assets / 'casmi_source_bundle'
for name, expected in expected_sources.items():
    with (source_mount / name).open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != expected:
            raise RuntimeError(f'Source checksum mismatch for {name}')
shutil.copytree(source_mount, source, dirs_exist_ok=True)
for name, content in overlay.items():
    (source / name).parent.mkdir(parents=True, exist_ok=True)
    (source / name).write_bytes(base64.b64decode(content))
(source / 'SMILES_decoder_module/MS-GPT/ms_gpt_mlm.pt').symlink_to(assets / 'ms_gpt_mlm.pt')
environment = dict(os.environ, PYTHONPATH=str(source), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1')
probe = "import torch, rdkit, safe, transformers; assert torch.cuda.is_available(); print('CASMI_RUNTIME',torch.__version__, rdkit.__version__, transformers.__version__, torch.cuda.get_device_name(0), flush=True)"
subprocess.run([sys.executable, '-c', probe], env=environment, cwd=source, check=True)
run = working / 'casmi_inference'
command = [sys.executable, '-u', '-m', 'spectrum_encoder_module.casmi_submission',
           '--data', str(data / 'test.parquet'), '--training', str(data / 'train.parquet'),
           '--sample', str(data / 'sample_submission.csv'), '--checkpoint', str(assets / 'recursive_mist.ckpt'),
           '--output', str(run)]
subprocess.run(command, cwd=source, env=environment, check=True)
report = json.loads((run / 'submission_report.json').read_text())
shutil.copyfile(run / 'submission.csv', working / 'submission.csv')
print('CASMI_SUBMISSION_READY', json.dumps(report), flush=True)
'''
    if preflight:
        source = source[:source.index('probe = ')] + '''
probe = """
import numpy as np
import pyarrow.parquet as pq
import sys
import torch
from pathlib import Path
from SMILES_decoder_module.generate import MSGPTDecoder
from spectrum_encoder_module.expanded_encoder import load_spectrum_encoder

torch.set_num_threads(2)
encoder = load_spectrum_encoder(Path(sys.argv[1]), 'cpu')
row = next(pq.ParquetFile(sys.argv[2]).iter_batches(batch_size=1)).to_pylist()[0]
feature, why = encoder.featurize(row)
assert feature is not None, why
value = encoder.predict([feature])
assert value.shape == (1, 4096) and np.isfinite(value).all()
decoder = MSGPTDecoder('cpu')
assert decoder.supports_formula('C8H9NO2')
print('CASMI_PREFLIGHT_OK', encoder.parameter_count, value.shape, len(decoder.tokenizer), flush=True)
"""
subprocess.run([sys.executable, '-c', probe, str(assets / 'recursive_mist.ckpt'), str(data / 'test.parquet')],
               cwd=source, env=environment, check=True)
'''
        notebook(HERE / 'preflight_job', 'casmi-offline-preflight', 'CASMI Offline Preflight', source,
                 datasets=(f'{OWNER}/{ASSETS}',), upstream=(f'{OWNER}/{WHEELS}',), competition=True)
        return
    if hybrid:
        source = source.replace("'--output', str(run)]", "'--output', str(run), '--formulas', '8', "
                                "'--representatives', '2', '--samples', '32']")
    upstream = (f'{OWNER}/{WHEELS}',)
    folder = 'hybrid_job' if hybrid else 'submission_job'
    if soft_tanimoto:
        folder = 'soft_tanimoto_submission_job'
        upstream += (f'{OWNER}/{CONTINUATION}',)
        source = source.replace("run = working / 'casmi_inference'\n", '''training_events = mounted('mist-cycle-events.jsonl')
completed = [event for line in training_events.read_text().splitlines()
             if (event := json.loads(line))['event'] == 'MIST_CONTINUATION_COMPLETE']
if len(completed) != 1 or completed[0]['loss_name'] != 'soft-tanimoto' or not completed[0]['improved']:
    raise RuntimeError('The selected soft-Tanimoto training run is missing or did not improve')
checkpoint = training_events.with_name('selected.ckpt')
import torch
payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
expected = completed[0]['best']
if payload['selection']['validation'] != expected or abs(expected['tanimoto'] - 0.37390546401865216) > 1e-9:
    raise RuntimeError('Mounted checkpoint differs from the selected soft-Tanimoto checkpoint')
del payload
print('CASMI_SELECTED_CHECKPOINT', checkpoint, expected, flush=True)
run = working / 'casmi_inference'
''').replace("str(assets / 'recursive_mist.ckpt')", "str(checkpoint)")
    notebook(HERE / folder, 'casmi-recursive-mist-submission', 'CASMI Recursive MIST Submission', source,
             gpu=True, datasets=(f'{OWNER}/{ASSETS}',), upstream=upstream, competition=True)


if __name__ == '__main__':
    import sys
    for task in sys.argv[1:]:
        {'wheels': wheels, 'assets': assets, 'submission': submission, 'preflight': lambda: submission(True),
         'hybrid': lambda: submission(hybrid=True),
         'soft-tanimoto': lambda: submission(hybrid=True, soft_tanimoto=True)}[task]()

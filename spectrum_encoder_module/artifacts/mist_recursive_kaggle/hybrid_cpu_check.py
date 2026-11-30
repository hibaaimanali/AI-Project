from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json, sqlite3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from spectrum_encoder_module.casmi_library import spectral_matches
from spectrum_encoder_module.casmi_formula import formula_mass
from spectrum_encoder_module.casmi_submission import _rank, _training_structures, _state, _insert_prompts

src=Path('enveda-CASMI26-molecule-id-mass-spectra/train.parquet')
columns=['adduct','precursor_mz','inchikey14','normalized_smiles','molecular_formula','ms2_mzs','ms2_normalized_intensities']
rows=next(pq.ParquetFile(src).iter_batches(batch_size=32768,columns=columns))
by_key=defaultdict(list)
for row in rows.to_pylist():
    if row['adduct']=='[M+H]+' and len(row['ms2_mzs'])>=15:
        by_key[row['inchikey14']].append(row)
sample=[v for v in by_key.values() if len(v)>=2 and v[0]['ms2_mzs']!=v[1]['ms2_mzs']][:40]
assert len(sample)==40
queries={str(i): [v[0]] for i,v in enumerate(sample)}
with TemporaryDirectory() as td:
    ref=Path(td)/'ref.parquet'
    pq.write_table(pa.Table.from_batches([rows]),ref)
    found=spectral_matches(ref, queries, skip_identical=True)
    n=sum(bool(found.get(str(i))) and found[str(i)][0][3]==v[0]['normalized_smiles'] for i,v in enumerate(sample))
    assert n >= 20, n
    row=sample[0][0]
    formula=row['molecular_formula']
    h={'neutral_mass':formula_mass(formula),'formula_candidates':[{'formula':formula,'score':1,'mass_error_ppm':0}]}
    pool=_training_structures(ref,{'0':h})
    assert row['normalized_smiles'] in pool[formula]
    con=sqlite3.connect(':memory:')
    _state(con,{})
    _insert_prompts(con,'0',[formula],[bytes(512)])
    con.execute('UPDATE decoder_inputs SET candidates=?',(json.dumps([{'smiles':'CCCC','formula':'C4H10','count':24}]),))
    out=_rank(con,'0',np.zeros((1,512),dtype=np.uint8),h,
              [(1.,.9,10,row['normalized_smiles'])],[(formula,s) for s in pool[formula]])
    assert out[0]['library_cosine']==.9 and out[0]['mass_error_ppm']<1
    print(f'Held-out spectrum lookup: {n}/40 correct first, {len(found)}/40 above evidence threshold; rank integration passed')

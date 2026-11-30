from pathlib import Path
import json
from spectrum_encoder_module.data import DEFAULT_DATA
from spectrum_encoder_module.full_pipeline import run_pipeline
root=Path('spectrum_encoder_module/artifacts')
data=DEFAULT_DATA
import sys
tag, limit, batch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if tag.startswith("baseline"):
 import importlib.util
 spec=importlib.util.spec_from_file_location('old_generation', root/'msgpt_baseline_generation.py')
 old=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(old)
 import SMILES_decoder_module.cached_generation as generation
 generation.CachedGeneration=lambda *args, prefix_attention=False, **kwargs: old.CachedGeneration(*args, **kwargs)
directory=root/tag
summary=run_pipeline(data,None,directory/'results.sqlite3',max_rows=limit,samples=int(sys.argv[4]) if len(sys.argv)>4 else 4,batch_size=256,compile_backend="eager",cuda_graph=True,decoder_batch_size=batch,oracle_only=True,prefix_attention=not tag.startswith("baseline"))
(directory/'summary.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)



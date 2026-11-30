from pathlib import Path
import sqlite3, sys
import numpy as np
import torch
from rdkit import rdBase
from time import perf_counter
from SMILES_decoder_module.generate import MSGPTDecoder
import SMILES_decoder_module.cached_generation as gen

mode=sys.argv[1]
batch=int(sys.argv[2])
device='cuda'
torch.set_num_threads(4)
if mode in ('fixed', 'compact_sampler'):
 encode = gen._encode_compact_condition
 def stable_encode(model, fingerprint, formula):
  context, mask = encode(model, fingerprint, formula)
  width = model.fp_encoder.max_active_bits + formula.shape[-1]
  width = max(width, context.shape[1])
  return torch.nn.functional.pad(context, (0, 0, 0, width-context.shape[1])), torch.nn.functional.pad(mask, (0,width-mask.shape[1]))
 gen._encode_compact_condition = stable_encode
if mode=='compact_sampler':
 def sample(logits):
  values, indices=logits.topk(50)
  probs=values.softmax(dim=-1)
  cumulative=probs.cumsum(dim=-1)
  probs=probs.masked_fill(cumulative-probs > 0.95,0)
  return indices.gather(1,torch.multinomial(probs,1))
 gen._sample_full_vocabulary=sample

if mode in ('tokens_only_sampler','tokens_only_fp8'):
 def sample(logits):
  values, indices = logits.topk(50)
  probabilities = values.softmax(dim=-1)
  mask = probabilities.cumsum(dim=-1) - probabilities > 0.95
  return indices.gather(1,torch.multinomial(probabilities.masked_fill(mask,0),1))
 gen._sample_full_vocabulary = sample
orig=gen.GraphedDecodeStep.run
times=[]
steps=[]
def timed(self,*args,**kwargs):
 torch.cuda.synchronize()
 start=perf_counter()
 out=orig(self,*args,**kwargs)
 torch.cuda.synchronize()
 times.append(perf_counter()-start)
 candidates=out.cpu().numpy()
 steps.append((candidates==self.eos.item()).argmax(axis=1))
 return out
gen.GraphedDecodeStep.run=timed
decoder=MSGPTDecoder(device)
decoder.enable_cached_generation('eager',cuda_graph=True,graph_batch_size=batch,prefix_attention=True)
if mode=='tokens_only_fp8':
 from transformers.pytorch_utils import Conv1D
 class FP8Linear(torch.nn.Module):
  def __init__(self, layer):
   super().__init__()
   weight = layer.weight.detach()
   weight = weight.t().contiguous() if isinstance(layer, Conv1D) else weight.contiguous()
   self.scale = (weight.float().abs().amax() / 448).clamp_min(1e-8)
   self.weight = (weight.float()/self.scale).to(torch.float8_e4m3fn).t()
   self.bias = layer.bias.detach() if layer.bias is not None else None
   self.input_scale = torch.tensor(0.125, device=weight.device)
  def forward(self, x):
   matrix = x.reshape(-1,x.shape[-1])
   matrix = (matrix*8).clamp(-448,448).to(torch.float8_e4m3fn)
   out = torch._scaled_mm(matrix,self.weight,self.input_scale,self.scale,bias=self.bias,out_dtype=torch.float16,use_fast_accum=True)
   return out.view(*x.shape[:-1],out.shape[-1])
 with torch.no_grad():
  for block in decoder.model.transformer.h:
   block.attn.c_attn = FP8Linear(block.attn.c_attn)
   block.attn.c_proj = FP8Linear(block.attn.c_proj)
   block.mlp.c_fc = FP8Linear(block.mlp.c_fc)
   block.mlp.c_proj = FP8Linear(block.mlp.c_proj)
  for layer in decoder.model.cross_attn_layers.values():
   layer.cross_attn.q_proj = FP8Linear(layer.cross_attn.q_proj)
   layer.cross_attn.out_proj = FP8Linear(layer.cross_attn.out_proj)
   layer.ffn[0] = FP8Linear(layer.ffn[0])
   layer.ffn[3] = FP8Linear(layer.ffn[3])
if mode.startswith('tokens_only'):
 decoder.generate_batch=decoder.sample_batch
if mode=='canonical_cache':
 from rdkit import Chem
 from functools import lru_cache
 import ms_gpt.utils.mol_repair as repair
 original = decoder.molecule_data
 @lru_cache(maxsize=8192)
 def canonical_smiles(smiles):
  mol = Chem.MolFromSmiles(smiles)
  return Chem.MolToSmiles(mol) if mol is not None else None
 def cached(smiles):
  canonical = canonical_smiles(smiles)
  return original(canonical) if canonical else None
 decoder.molecule_data=cached
root=Path('spectrum_encoder_module/artifacts')
with sqlite3.connect(root/'baseline_oracle_2539_b32/results.sqlite3') as c:
 rows=c.execute('select formula,fingerprint from decoder_inputs order by id limit 128').fetchall()
from itertools import batched
all_times=[]
for i, chunk in enumerate(batched(rows,batch)):
 formulas,packed=zip(*chunk)
 fp=np.unpackbits(np.stack([np.frombuffer(x,dtype=np.uint8) for x in packed]),axis=1)
 torch.manual_seed(43+i*batch)
 start=perf_counter()
 if mode=='chem_profile' and i==10:
  import cProfile
  profiler=cProfile.Profile()
  profiler.enable()
 with rdBase.BlockLogs():
  decoder.generate_batch(fp,formulas,25)
 if mode=='chem_profile' and i==10:
  profiler.disable()
  profiler.print_stats(sort='tottime')
  break
 all_times.append(perf_counter()-start)
 print(i,round(all_times[-1],3),round(times[-1],3), np.mean(steps[-1]),max(steps[-1]),flush=True)
print('stats',128/sum(all_times),sum(times)/sum(all_times),'EOS tokens',np.percentile(np.concatenate(steps),[50,90,95,99,100]),'peak MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)








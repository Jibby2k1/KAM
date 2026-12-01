"""Exercise historical decoding control flow with synthetic CPU logits and no weights."""
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"stage-v1"))
from common import plan,write
import eval_kam_pretrained as old
from runner import generated
import torch


class Stack:
    def __init__(self):
        self.resets=0
    def reset(self):
        self.resets+=1


class Tokenizer:
    pad_token_id=0
    def decode(self,ids,skip_special_tokens):
        return "#### 123\n"
    def batch_decode(self,ids,skip_special_tokens):
        return [self.decode(x,skip_special_tokens) for x in ids]


def cpu_pad(rows,pad):
    n=max(map(len,rows))
    ids=[[pad]*(n-len(r))+r for r in rows]
    mask=[[False]*(n-len(r))+[True]*len(r) for r in rows]
    return torch.tensor(ids),torch.tensor(mask,dtype=torch.bool)


def synthetic_logits(model,stack,tokens,mask,cached=None,use_cache=False):
    advance=0 if cached is None else cached
    net=torch.zeros((len(tokens),7))
    net[:,5 if advance!=17 else 3]=1.
    observations.append((tokens.shape[-1],mask.shape[-1],use_cache))
    return net,advance+1


observations=[]
old.pad=cpu_pad
old.next_logits=synthetic_logits
cfg=plan()
runtime=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None))
model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[3]))
stack=Stack()
tok=Tokenizer()
rows=[[1,2],[4,5,6]]
text,trace,_=generated(old.generate,runtime,model,stack,tok,rows,cfg)
assert trace==[{"stop":"eos","generated":17}]*2
assert observations[0]==(3,3,True) and observations[-1]==(1,20,True)
ordinary_steps=len(observations)
observations.clear()
_,forced,_=generated(old.generate,runtime,model,stack,tok,rows,cfg,force=True)
assert len(observations)==32 and observations[-1]==(1,34,True)
assert forced==[{"stop":"budget","generated":32}]*2
assert model.generation_config.eos_token_id==[3] and stack.resets==4
write(ROOT/"inherited-generation-fixture.json",{"synthetic_cpu_only":True,"inherited_decode_steps":ordinary_steps,
    "generated_marker_did_not_end_at_16":True,"EOS_restored_after_forced_32":True,
    "cached_attention_mask_growth_checked":True,"model_weight_loads":0,"inference_outcomes":0})

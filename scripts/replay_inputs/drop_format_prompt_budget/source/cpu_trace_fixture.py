"""Match the historical decoder on synthetic CPU logits around both EOS boundaries."""
from pathlib import Path
import sys
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"stage-v1"))
from common import write
import eval_kam_pretrained as original
from runner import NEVER_NUMERIC,clipped,greedy
from numeric_diagnostic import fixture
import torch


class Stack:
    def reset(self):
        pass


class Tokenizer:
    pad_token_id=0
    def decode(self,ids,skip_special_tokens):
        return "#### 100\n"
    def batch_decode(self,ids,skip_special_tokens):
        return [self.decode(k,skip_special_tokens) for k in ids]


def leftpad(rows,padid):
    m=max(map(len,rows))
    x=torch.tensor([[padid]*(m-len(r))+r for r in rows])
    return x,x!=padid


STOP=(1,16,31,32,33,64,96,None)


def thinlogits(model,stack,x,mask,cached=None,use_cache=False):
    assert use_cache and x.dtype==torch.int64 and mask.dtype==torch.bool
    step=1 if cached is None else cached+1
    y=torch.zeros([len(x),9])
    for i,stop in enumerate(STOP):
        y[i,3+i%2 if stop==step else 5+i%2]=1.
    if step>1:
        assert x.shape==(8,1) and mask.shape[1]==9+step-1
    return y,step


def main():
    original.pad=leftpad
    original.next_logits=thinlogits
    model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[3,4]))
    stack=Stack()
    tok=Tokenizer()
    rows=[[i+1]*i for i in range(2,10)]
    longer=greedy(torch,leftpad,thinlogits,model,stack,tok,rows,96)
    counts={}
    for k in (32,96):
        old=[]
        texts=original.generate(model,stack,tok,rows,"gsm8k",max_new_tokens=k,trace=old,numeric_stop_pattern=NEVER_NUMERIC)
        current=[clipped(v,k) for v in longer]
        assert current==old and texts==tok.batch_decode([x[0] for x in current],skip_special_tokens=True)
        counts[str(k)]=len(current)
    assert all(v["first_eos"]==({"step":s,"token_id":3+i%2} if s is not None else None)
                   for i,(v,s) in enumerate(zip(longer,STOP,strict=True)))
    forced=greedy(torch,leftpad,thinlogits,model,stack,tok,rows,96,force=True)
    assert all(v["first_eos"] is None and len(v["tokens"])==96 for v in forced)
    assert model.generation_config.eos_token_id==[3,4]
    write(BASE/"trace-fixture.json",{"legacy_exact_generation_parity_by_cap":counts,
        "synthetic_eos_steps_cover_32_and_96_boundaries":True,
        "both_eos_id_identities_verified":True,"forced_96_keeps_existing_eos_configuration":True,
        "number_parser":fixture(),"gpu_forwards":0,"private_source_rows_scored":0})


if __name__=="__main__":
    main()

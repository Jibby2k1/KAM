"""Exercise the exact scalar A/B runner interface with CPU-generated data."""
from pathlib import Path
import sys
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"stage-v1"))
from common import write
import runner
import torch


def main():
    dev=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None),float32=torch.float32,
                        bool=torch.bool,isfinite=torch.isfinite)
    events=[]
    def pad(rows,pad_id):
        n=max(map(len,rows))
        rows=[[pad_id]*(n-len(r))+r for r in rows]
        token=torch.tensor(rows)
        return token,token!=pad_id
    def old_logits(model,stack,token,mask):
        assert mask.dtype==torch.bool and token.shape==mask.shape
        assert mask.sum(1).tolist()==[2,3,2,3]
        result=torch.zeros(4,99,dtype=torch.float32)
        result[:,32]=torch.tensor([4.,1.,2.,5.])
        result[:,33]=torch.tensor([2.,4.,1.,3.])
        return result,None
    stack=SimpleNamespace(reset=lambda:events.append(True))
    out,time=runner.read_batch(dev,pad,old_logits,object(),SimpleNamespace(pad_token_id=0),
                              stack,[[3,5],[5,6,3],[7,9],[3,4,5]],[32,33])
    assert events==[True,True] and out==[[4.,2.],[1.,4.],[2.,1.],[5.,3.]] and time>=0
    write(BASE/"cpu-ab-runner-fixture.json",{"literal_vocabulary_readout_ids":[32,33],
          "both_candidate_order_rows_kept":True,"original_style_boolean_pad_fixture":True,
          "gpu_forwards":0,"checkpoint_weights_opened":False})


if __name__=="__main__":
    main()

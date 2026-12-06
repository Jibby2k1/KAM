"""Prefix-causal in-window byte inventory for an ordinary-LM pretraining bridge."""
import numpy as np
import torch
from torch.nn import functional as F


def candidates(tokens, width=24, min_age=8, max_depth=4):
    """Record s reads x[s+1], already observed at query t when t-s >= min_age."""
    assert tokens.ndim==2 and min_age>=1 and width>0 and max_depth>=1 and tokens.shape[1]>0
    length=tokens.shape[1]
    positions=torch.arange(length,device=tokens.device)
    causal=(positions[:,None]-positions[None,:])>=min_age
    equal=tokens[:,:,None]==tokens[:,None,:]
    depth=equal.to(torch.int32)
    extend=equal
    for delta in range(1,min(max_depth,length)):
        older=F.pad(equal[:,:length-delta,:length-delta],(delta,0,delta,0),value=False)
        extend=extend&older
        depth=depth+extend
    ranked=torch.where(causal&(depth>0),
                       depth*(length+1)+positions[None,None,:],-1)
    index=ranked.topk(min(width,length),dim=-1).indices
    picked=ranked.gather(2,index)>=0
    age=positions[None,:,None]-index
    hit_depth=depth.gather(2,index)
    output=tokens.gather(1,(index+1).clamp_max(length-1).flatten(1)).reshape_as(index)
    return torch.where(picked,output,0),torch.where(picked,age,0),torch.where(picked,hit_depth,0)


def reference(tokens, width=24, min_age=8, max_depth=4):
    result=np.zeros((tokens.shape[0],tokens.shape[1],min(width,tokens.shape[1]),3),dtype=np.int64)
    for batch,x in enumerate(tokens):
        for t in range(len(x)):
            found=[]
            for start in range(t-min_age+1):
                depth=0
                for j in range(min(max_depth,start+1)):
                    if x[t-j]!=x[start-j]:
                        break
                    depth+=1
                if depth:
                    found.append((int(x[start+1]),t-start,depth))
            found.sort(key=lambda a:(-a[2],a[1]))
            for j,item in enumerate(found[:width]):
                result[batch,t,j]=item
    return result


def fixture():
    g=torch.Generator().manual_seed(4182)
    for length in (9,33,128):
        inputs=torch.randint(8,(6,length),generator=g)
        val=torch.stack(candidates(inputs),dim=-1)
        np.testing.assert_array_equal(val.numpy(),reference(inputs.numpy()))
        for prefix in (3,7,9,min(60,length)):
            edited=inputs.clone()
            edited[:,prefix:]=(edited[:,prefix:]+3)%8
            compare=torch.stack(candidates(edited),dim=-1)
            np.testing.assert_array_equal(compare[:,:prefix],val[:,:prefix])
    print("1,020 causal byte queries reproduce brute enumeration and survive masked future edits.")


if __name__=="__main__":
    torch.set_num_threads(1)
    fixture()

"""Commission the shared zero-residual initialization for the next matched fit."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from score_cross import pinned_model

RANK=8
BLOCKS=(3,4,5)


class ResidualAdapter(nn.Module):
    def __init__(self, frozen, width, rank=RANK):
        super().__init__()
        self.frozen=frozen
        self.left=nn.Linear(width,rank,bias=False)
        self.right=nn.Linear(rank,width,bias=False)
        nn.init.normal_(self.left.weight, std=1/math.sqrt(width))
        nn.init.zeros_(self.right.weight)

    def forward(self,hidden):
        return self.frozen(hidden)+self.right(self.left(hidden))


def install(model,seed):
    torch.manual_seed(seed)
    model.requires_grad_(False)
    model.eval()
    width=model.config.n_embd
    dtype=next(model.parameters()).dtype
    device=next(model.parameters()).device
    for layer in BLOCKS:
        head=model.transformer.h[layer].attn
        head.c_proj=ResidualAdapter(head.c_proj,width).to(device=device,dtype=dtype)
    return [p for p in model.parameters() if p.requires_grad]


def check(root):
    cpu=torch.device("cpu")
    model=pinned_model(root,cpu)
    inputs=torch.randint(0,model.config.vocab_size,(2,19),generator=torch.Generator().manual_seed(105))
    with torch.no_grad():
        reference=model(inputs,use_cache=False).logits
    allowed=install(model,881431)
    logits=model(inputs,use_cache=False).logits
    torch.testing.assert_close(reference,logits,atol=0,rtol=0)
    y=inputs[:,1:].contiguous()
    first=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),y.flatten())
    first.backward()
    blocked=[p for p in model.parameters() if not p.requires_grad]
    assert all(p.grad is None for p in blocked)
    for num in BLOCKS:
        adapter=model.transformer.h[num].attn.c_proj
        assert torch.count_nonzero(adapter.left.weight.grad)==0
        assert torch.isfinite(adapter.right.weight.grad).all()
        assert torch.count_nonzero(adapter.right.weight.grad)>0
    print(json.dumps({"initial_logits_exact":True,"trainable_parameters":sum(p.numel() for p in allowed),
                      "target_blocks":list(BLOCKS),"rank":RANK,"loss":first.item(),
                      "base_grads_absent":True,"all_adapter_outputs_have_gradient":True},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    check(args.root)

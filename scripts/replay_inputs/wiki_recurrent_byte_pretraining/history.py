"""Rebuild only the recurrent contribution from a capped exact history."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from byte_model import ARCH, SEEDS, WIDTH
from driver import load_model, read_tape, token_losses
from raw_base import amp, atomic_json

CAPS = (16,32)
STEPS = (256,1024,4096)


class CappedFront(nn.Module):
    def __init__(self, front, cap):
        super().__init__()
        self.front, self.cap = front, cap

    def forward(self, tokens):
        original = self.front
        e = original.base(tokens)
        if e.shape[1] <= self.cap+1:
            return original(tokens)
        with torch.autocast(tokens.device.type,enabled=False):
            states, _ = original.recurrent(e.float())
            prefix = F.pad(states[:, :self.cap],(0,0,1,0))
            windows = e[:, 1:-1].float().unfold(1,self.cap,1).transpose(-1,-2)
            b, n, k, d = windows.shape
            assert n+self.cap+1==e.shape[1]
            _, last = original.recurrent(windows.reshape(b*n,k,d))
            suffix = last[0].reshape(b,n,-1)
        return e+original.project(torch.cat((prefix,suffix),dim=1))


def fixture():
    from byte_model import build
    token = torch.randint(256,(2,47),generator=torch.Generator().manual_seed(512389))
    front = build(SEEDS[0],"dot","recurrent").token_embedding
    front.project.weight.data.normal_(0.,.1)
    e = front.base(token)
    for k in CAPS:
        model=CappedFront(front,k)
        output=model(token)
        native=front(token)
        torch.testing.assert_close(output[:,:k+1],native[:,:k+1],atol=1e-6,rtol=1e-6)
        for pos in (k+1,46):
            _, st=front.recurrent(e[:,pos-k:pos])
            torch.testing.assert_close(output[:,pos], e[:,pos]+front.project(st[0]),atol=1e-6,rtol=1e-6)


@torch.inference_mode()
def scoring(net, rows, device):
    vals=[]
    for block in rows.split(16):
        si=block.long()
        with amp(device):
            pred=net(si[:,:-1])
        nll=token_losses(pred,si[:,1:]).double()
        # Fold sums across targets before exporting aggregate per-article results.
        vals.append(torch.stack((nll.sum(1),nll[:,:16].sum(1),nll[:,32:].sum(1)),dim=-1).cpu().numpy())
    return np.concatenate(vals)


def run(tape,stage,seed):
    roles,digest=read_tape(tape,("test",))
    windows, groups = roles["test"]
    indices = np.random.default_rng(771923).permutation(len(windows))[:1024]
    ids, counts = np.unique(groups[indices], return_inverse=True)
    device=torch.device("cuda")
    rows = torch.from_numpy(windows[indices]).to(device)
    root=stage/str(seed)/"recurrent"
    fit=json.loads((root/"fit.safe.json").read_text())
    assert fit["tape_sha256"]==digest
    report={}
    mark=sha256(indices.astype("<u4").tobytes()).hexdigest()
    for a in ARCH:
        ages={}
        for i in STEPS:
            net=load_model(root,seed,"recurrent",a,i,fit,device)
            origin=net.token_embedding
            vals={"native":scoring(net,rows,device)}
            for cap in CAPS:
                net.token_embedding=CappedFront(origin,cap)
                vals[str(cap)]=scoring(net,rows,device)
            ages[i]={j:[np.bincount(counts,weights=z[:,s]).tolist() for s in range(z.shape[1])]
                     for j,z in vals.items()}
        report[a]=ages
    atomic_json(root/"history.safe.json",{"tape_sha256":digest,"index_sha256":mark,
                                        "article_windows":np.bincount(counts).tolist(),"arms":report})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path,nargs="?")
    p.add_argument("stage",type=Path,nargs="?")
    p.add_argument("seed",type=int,choices=SEEDS,nargs="?")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.tape is None:
        fixture()
    else:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            run(a.tape,a.stage,a.seed)

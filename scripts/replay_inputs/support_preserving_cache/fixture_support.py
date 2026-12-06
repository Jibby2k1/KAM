"""Numeric fixture for count normalization, active misses, and resumed fits."""
import tempfile
from pathlib import Path

import numpy as np
import torch

from membership import measure
from native_count import MAX_ORDER,train
from native_tape import SPAN,TARGETS,make_bank,sha,write
from strong_features import features,probabilities
from strong_gate import Read,assess,get,mixture,rank_loss,tune


def fixture():
    torch.set_num_threads(2)
    rng=np.random.default_rng(1132)
    raw=rng.integers(30,38,(32,SPAN+TARGETS),dtype=np.uint8)
    banks=np.stack([make_bank(r.tobytes()) for r in raw])
    model=train(raw[:,-MAX_ORDER-TARGETS:])
    f=features(raw,banks,model,64,7)
    dense=np.broadcast_to(np.arange(256),(len(raw),256))
    p=probabilities(raw[:,-MAX_ORDER-TARGETS:-TARGETS],dense,model,64,7)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-12,rtol=0)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        path=root/"fit.npz"
        np.savez(path,docs=np.repeat(np.arange(8),128),**f)
        write(root/"fit-features.json",dict(roles={"fit":{"sha256":sha(path)}}))
        new,_=get(root,"fit","fit")
        assert new.depth.dtype==torch.int16
        b=new.select(np.arange(512))
        for mode in ("affine","product","affine_rank","product_rank"):
            net=Read(mode)
            for regime in ("free","preserve"):
                g,w=net(b)
                loss=rank_loss(b,g,w,regime).mean()
                loss.backward()
                assert float(loss.detach())>0 and torch.isfinite(net.gate.grad).all()
                metrics=assess(b,g,w,regime)
                assert metrics["max_sham"]==0 and metrics["max_restore"]<1e-12
                measure(b,g.detach(),w.detach(),regime)
                assert 0<=tune(b,regime)<=.95
                hit=b.gold.any(1)
                if regime=="preserve":
                    pred=mixture(b,g,(w*b.gold).sum(1),regime)
                    assert torch.equal(pred[~hit],b.p[~hit])
    print("Dense count normalization, signed depth indexing, nested gradients, exact miss invariance and matched edits passed")


if __name__=="__main__":
    fixture()

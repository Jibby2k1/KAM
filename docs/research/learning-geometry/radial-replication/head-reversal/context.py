"""Check that each attention layer can access the full causal prefix."""
import torch as t

def assert_full(m):
    for block in m.body[:2]:
        assert t.equal(block.future,t.ones_like(block.future).triu(1))


def install_prior(m, kind):
    """Three preferred causal positions and one collective unit of residual weight."""
    assert kind in ('recent', 'spread')
    assert_full(m)
    for block in m.body[:2]:
        index=t.arange(len(block.future),device=block.future.device)
        q,k=index[:,None],index[None,:]
        recent=(k<=q)&(k>=q-2)
        favored=recent if kind=='recent' else (k==q)|(k==q//3)|(k==(2*q)//3)
        penalty=(q-2).clamp_min(1).double().log()
        bias=t.where((k<=q)&~favored,-penalty,0.).to(block.qkv.weight.dtype)
        block.register_buffer('range_bias',bias)
        block.register_buffer('recent_mask',recent)
        block.measure_recent=False


def mass(block, weights):
    n=weights.size(-1)
    return (weights * block.recent_mask[:n,:n]).sum(-1,dtype=t.double)


@t.no_grad()
def recent_probe(m,probe,dev):
    """Use the first eight dev windows and all queries. Only the two blocks are needed."""
    from base import first, inp, gate
    x,a=dev[0][:8,:-1],dev[1][:8]
    layers=m.body[:2]
    for b in layers:
        assert getattr(b,'patch',None) is None
        b.measure_recent=True
    try:
        h=first(m,x,a,inp(a,a,'L'))
        m.body[1](gate(m,h,probe(h).squeeze(-1),a,a,'L'))
        return t.stack([b.recent_measure for b in layers])
    finally:
        for b in layers:b.measure_recent=False

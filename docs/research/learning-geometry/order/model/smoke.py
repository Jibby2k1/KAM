"""Synthetic CPU tests. Run from the model directory with PyTorch 2.7.1."""
import torch as t
import shape, relative, paths

def initialize(seed, arm, counts):
    net = shape.network(seed, arm[0])
    prior = (counts.double() + 0.5).log()
    with t.no_grad():
        net.vocab.bias.add_((prior - prior.mean()).float())
    return relative.attach(shape, net, arm)

def check():
    t.set_num_threads(1)
    g = t.Generator().manual_seed(903)
    counts = t.randint(0, 100, (2046,), generator=g)
    ids = t.randint(0, 2046, (3, 23), generator=g)
    for arm in relative.ARMS:
        net = initialize(7311, arm, counts).double()
        scores, states = net(ids)
        scores.square().mean().backward()
        assert all(p.grad is not None and t.isfinite(p.grad).all() for p in net.parameters())
        assert 'body.0.relative' not in net.state_dict()
        t.testing.assert_close(net(ids[:, :6])[0], scores[:, :6], atol=1e-11, rtol=0.)
        b = net.body[0].relative
        assert b[1:].count_nonzero() == b[:, :2].count_nonzero() == b.triu(1).count_nonzero() == 0
        if arm[1] == 'N':
            assert not b.count_nonzero()
        else:
            rows = t.arange(2, 128)
            assert b.count_nonzero() == 126
            t.testing.assert_close(b[0, rows, rows-int(arm[1])].exp(), t.full((126,),32.,dtype=b.dtype))
    with t.no_grad():
        net = initialize(7311,'D1',counts).double()
        paths.invariants(net)
        x = net.embed(ids) + net.pos[:ids.size(1)]
        out = paths.batch(net,x)
        t.testing.assert_close(out[0],net(ids)[1],atol=1e-11,rtol=0.)
        control = initialize(7311,'DN',counts).double()
        t.testing.assert_close(out[1],control(ids)[1],atol=1e-11,rtol=0.)
        n, err = paths.spotcheck(net,x,out,ids.size(1))
        print('Six variants passed. Prefix checks', n, 'maximum absolute error', err)

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions to run the tests')
    check()

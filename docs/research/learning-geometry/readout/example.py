"""CPU worked example. Cross the gradients on one graph and check against two independent graphs."""
import torch as t
from torch.nn import functional as F


def update_gradients(net, x, y, vote, active, matrix_ordinary):
    """net maps x to vocabulary logits and has a distinct output matrix net.vocab.weight."""
    logits = net(x)
    ordinary = F.cross_entropy(logits, y, reduction='none')
    mass = vote.gather(1, y[:, None]).squeeze(1)
    # Numerical shortcut for this small example. In extreme regimes use logaddexp.
    mixed = ordinary - t.log1p(.15 * active.to(ordinary.dtype) * (mass * ordinary.exp() - 1))
    body, head = (mixed, ordinary) if matrix_ordinary else (ordinary, mixed)
    net.zero_grad(set_to_none=True)
    matrix, = t.autograd.grad(head.mean(), net.vocab.weight, retain_graph=True)
    body.mean().backward()
    net.vocab.weight.grad = matrix


class Small(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = t.nn.Linear(4, 5)
        self.norm = t.nn.LayerNorm(5)
        self.vocab = t.nn.Linear(5, 3)

    def forward(self, x):
        return self.vocab(self.norm(self.embed(x).tanh()))


def check():
    t.manual_seed(92)
    net = Small().double()
    x = t.randn(5, 4, dtype=t.float64)
    y = t.tensor([0, 0, 2, 1, 2])
    vote = t.tensor([[1,0,0], [0,1,0], [2,0,1], [0,0,0], [1,1,1]], dtype=x.dtype)
    active = vote.sum(1) > 0
    vote /= vote.sum(1, keepdim=True).clamp_min(1)
    def dense(mix):
        p = net(x).softmax(1)
        alpha = mix * .15 * active[:, None].to(x.dtype)
        q = (1-alpha) * p + alpha * vote
        return -q.gather(1, y[:, None]).log().mean()
    ref = [t.autograd.grad(dense(mix), tuple(net.parameters())) for mix in [0,1]]
    assert min((s-r).abs().max() for s,r in zip(*ref)) > 1e-8
    for c in (False, True):
        update_gradients(net, x, y, vote, active, c)
        for i,(name,v) in enumerate(net.named_parameters()):
            j = int(c) if name != 'vocab.weight' else int(not c)
            t.testing.assert_close(v.grad, ref[j][i], atol=1e-12, rtol=0)
    print('Both gradient assignments match the dense loss on every parameter.')


if __name__ == '__main__':
    check()

"""One matched cell. Use float64. Targets are available only during fitting or evaluation.

Positions and last-two-token matching are done before calling these functions.
The rows are q, then one bank example per eligible host. Exclude the query host.
"""
from itertools import combinations
import math
import torch
from torch.nn.functional import normalize

def assignments(hidden, projection, scale):
    """Assign query and reference to distinct candidates using only hidden states."""
    assert len(hidden) >= 4 and scale > 0
    z = normalize(hidden, dim=1) @ projection.T
    ids = range(1, len(hidden))
    triples = [(r, a, b) for r in ids for a, b in combinations(ids, 2) if r not in (a, b)]
    r, a, b = torch.tensor(triples, device=hidden.device).T
    logits = ((z[0] - z[r]) * (z[a] - z[b])).sum(1) / scale
    return logits.sigmoid(), r, a, b

def predict(logits, bank_labels, match):
    """Return corrected logits. No query outcome argument."""
    p, _, a, b = match
    u = -logits[1:].softmax(-1)
    u[torch.arange(len(bank_labels), device=u.device), bank_labels] += 1
    d = ((p - 0.5)[:, None] * (u[a - 1] - u[b - 1])).mean(0)
    return logits[0] + d

def gains(logits, labels, match, median_sq):
    """Each value is maximized. Average over queries, giving every query one vote."""
    assert median_sq > 0
    p, r, a, b = match
    u = -logits.softmax(-1)
    u[torch.arange(len(u), device=u.device), labels] += 1
    new = predict(logits, labels[1:], match)
    log_gain = (new.log_softmax(-1) - logits[0].log_softmax(-1))[labels[0]]
    align = u[0] @ (new - logits[0])
    def entropy_gain(k):
        def e(i, j):
            return (math.log(k) * (u[i] - u[j]).square().sum(-1) / median_sq).exp()
        left = e(0, a) + e(r, b)
        right = e(0, b) + e(r, a)
        ratio = 0.8 + 0.1 * (p * left + (1 - p) * right)
        neutral = 0.8 + 0.05 * (left + right)
        return (ratio.log() - neutral.log()).mean()
    return torch.stack([log_gain, align, entropy_gain(7 / 8), entropy_gain(1 / 4)])

if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(53019)
    torch.set_default_dtype(torch.float64)
    for n in (4, 5, 12):
        h, z = torch.randn(n, 48), torch.randn(n, 17)
        y = torch.randint(17, (n,))
        w = torch.randn(8, 48, requires_grad=True)
        m = assignments(h, w, 1.)
        p, r, a, b = m
        assert len(p) == (n-1)*(n-2)*(n-3)//2
        native = predict(z, y[1:], m)
        reverse = predict(z, y[1:], (1-p, r, a, b))
        torch.testing.assert_close((native+reverse)/2, z[0], rtol=0., atol=1e-12)
        neutral = (torch.full_like(p, .5), r, a, b)
        torch.testing.assert_close(gains(z, y, neutral, 2.), torch.zeros(4), atol=1e-12, rtol=0.)
        gain = gains(z, y, m, 2.)
        price = (z[0].softmax(0) * (z[0].log_softmax(0) - native.log_softmax(0))).sum()
        torch.testing.assert_close(gain[1] - price, gain[0], atol=1e-12, rtol=0.)
        order = torch.cat((torch.tensor([0]), torch.randperm(n - 1) + 1))
        alt = gains(z[order], y[order], assignments(h[order], w, 1.), 2.)
        torch.testing.assert_close(alt, gain, atol=1e-12, rtol=0.)
        for k in range(4):
            grad = torch.autograd.grad(gain[k], w, retain_graph=True)[0]
            assert torch.isfinite(grad).all()
    print('Three cell sizes passed. Four objectives, label-free query, neutral and reverse, permutation and KL checks.')

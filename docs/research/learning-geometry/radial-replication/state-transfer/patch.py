"""Paired, frozen CC and CS comparison on the same causal prefixes."""
import numpy as np
import torch as t
from base import gate, last
from calibration import forward
from residual import rotate


def interventions(own, donor):
    # Never rotate over time, samples or heads. This is one fixed residual-space J.
    delta = donor - own
    rotated = rotate(delta)
    return own, donor, own + rotated, own - rotated


def suffix(m, probe, h, flags):
    # Preserve the recipient's own flag vector and the entire downstream reader.
    return last(m, gate(m, h, probe(h).squeeze(-1), flags, flags, 'L'))


def metrics(logits, targets, beta):
    z = logits.double()
    y = targets.unsqueeze(-1)
    truth = z.gather(-1, y)
    ids = t.arange(z.size(-1), device=z.device)
    rank = 1 + ((z > truth) | ((z == truth) & (ids < y))).sum(-1)
    q = z * beta
    nll = q.logsumexp(-1) - q.gather(-1, y).squeeze(-1)
    return t.stack([nll, rank.double().log()], 0).mean(2).T


@t.no_grad()
def compare(pair, panel):
    w, flags = panel
    assert len(pair) == 2 and w.shape == (len(flags), flags.size(1)+1)
    assert pair[0][3][0] == pair[1][3][0]
    for i, (m, probe, beta, trace, ref) in enumerate(pair):
        assert .5 <= beta <= 2.
        assert [bool(b.clamp_choice) for b in m.body[:2]] == [True, i==0]
        for b in m.body[:2]:
            assert b.patch is None and not b.capture
            b.patch = 'clamp'
    scores = []
    restored = np.ones(2, dtype=bool)
    try:
        for x, a in zip(w.split(32), flags.split(32)):
            cached = [forward(m, probe, x, a) for m, probe, *_ in pair]
            rows = []
            for i, (m, probe, beta, *_) in enumerate(pair):
                own, original = cached[i]
                donor = cached[1-i][0]
                values = []
                for j, h in enumerate(interventions(own, donor)):
                    logits = suffix(m, probe, h, a)
                    if j == 0:
                        assert t.equal(logits, original)
                    values.append(metrics(logits, x[:,1:], beta))
                restored[i] &= t.equal(suffix(m, probe, own, a), original)
                rows.append(t.stack(values))
            scores.append(t.stack(rows).cpu().numpy())
    finally:
        for m, *_ in pair:
            for b in m.body[:2]:
                b.patch = None
    result = np.concatenate(scores, axis=2)
    assert result.shape == (2,4,len(w),2) and np.isfinite(result).all() and restored.all()
    for i, (*_, ref) in enumerate(pair):
        np.testing.assert_allclose(result[i,0], ref, atol=1e-10, rtol=0)
    return dict(score=result, beta=np.array([p[2] for p in pair], dtype=np.float64),
                trace=np.stack([p[3] for p in pair]), restored=restored)


def write_patch(task, pair, panel):
    bag = compare(pair, panel)
    with open(f'patch-{task}.npz', 'xb') as f:
        np.savez_compressed(f, task=task, **bag)
    print(f'patch-{task}.npz', 'complete', flush=True)

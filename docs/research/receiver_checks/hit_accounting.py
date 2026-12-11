"""Pointwise information accounting on a conditional exponential tilt."""
import torch
from metric import scatter, tilted

TERMS = ('linear','predictive_kl','correction','gain','conditional_kl')


@torch.no_grad()
def terms(batch, shift, gold_probability):
    p = batch.data
    assert shift.shape == batch.base.shape and gold_probability.shape == p.gold_base.shape
    assert torch.equal(gold_probability[~p.hit], p.gold_base[~p.hit])
    assert torch.isfinite(shift).all() and torch.isfinite(gold_probability).all()
    hit = p.hit.double()
    # Explicitly normalize the scalar conditional to remove roundoff in support sums.
    base_total = scatter(batch.base, batch.row, batch.n)
    q = batch.base / base_total[batch.row]
    mean = scatter(q * shift, batch.row, batch.n)
    new, logz = tilted(q, shift, batch.row, batch.n)
    k = logz - mean
    # Compute the categorical KL separately to audit the log-partition calculation.
    direct = scatter(q * (q.log() - new.log()), batch.row, batch.n)
    assert torch.isfinite(direct).all() and k.min() >= -1e-11
    linear = hit * (shift[p.gold_index] - mean)
    predictive = batch.mass * k
    correction = (hit - batch.mass) * k
    gain = gold_probability.log() - p.gold_base.log()
    errors = torch.stack(((linear-predictive-correction-gain).abs().max(),
                          (k-direct).abs().max()))
    assert torch.isfinite(errors).all() and errors.max() < 1e-10, errors
    assert torch.equal(gain[~p.hit], torch.zeros_like(gain[~p.hit]))
    return torch.stack((linear,predictive,correction,gain,k),dim=1), errors

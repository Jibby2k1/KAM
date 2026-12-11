"""Explicit dense check with imperfect membership calibration and singular rows."""
from types import SimpleNamespace
import json
import torch
from metric import Batch
from accounting import terms


def run():
    torch.manual_seed(23714)
    n, width = 31, 13
    p = torch.randn(n, width, dtype=torch.float64).softmax(1)
    support = torch.rand(n, width) > .5
    support[0], support[1], support[2] = False, True, False
    support[2,1] = True
    y = torch.randint(width, (n,))
    y[2] = 1
    rows = torch.arange(n)
    hit = support[rows,y]
    slot = torch.zeros_like(support,dtype=torch.int64)
    slot[support] = torch.arange(int(support.sum()))
    features = torch.randn(n,width,6,dtype=torch.float64)
    mass = (p*support).sum(1)
    base = p[rows,y]
    panel = SimpleNamespace(features=features[support],mass=mass,row=support.nonzero()[:,0],
                            corrected=p[support],native=base,gold_base=base,
                            gold_index=slot[rows,y],hit=hit)
    batch = Batch(panel)
    errors = []
    for scale in (0.,1e-6,.03,.7,3.):
        theta = torch.randn(6,dtype=p.dtype) * scale
        shift = features @ theta
        unnormalized = p * support * shift.exp()
        actual = torch.where(support,unnormalized * (mass / unnormalized.sum(1).clamp_min(1e-50))[:,None],p)
        gold = actual[rows,y]
        torch.testing.assert_close(batch.gold(theta),gold,rtol=0,atol=1e-12)
        table, err = terms(batch,shift[support],gold)
        direct = (p * (p.log() - actual.log())).sum(1)
        torch.testing.assert_close(table[:,1],direct,rtol=0,atol=1e-12)
        torch.testing.assert_close(table[~hit,1],-table[~hit,2],atol=0,rtol=0)
        assert table[0].abs().max() == 0 and table[2].abs().max() < 1e-12
        if scale == 0:
            assert table.abs().max() < 1e-12
        if scale == .7:
            assert table[:,2].min() < 0 < table[:,2].max()
        errors.append(err)
    fault = batch.gold(theta)
    fault[1] *= .99
    try:
        terms(batch,shift[support],fault)
    except AssertionError:
        rejected = True
    else:
        raise AssertionError('Injected probability mismatch went undetected')
    return {'maximum_identity_and_kl_errors':torch.stack(errors).amax(0).tolist(),
            'scales':5,'rows_per_scale':n,'empty_singleton_full_support':True,
            'miss_cancellation':True,'perturbed_gold_rejected':rejected}


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))

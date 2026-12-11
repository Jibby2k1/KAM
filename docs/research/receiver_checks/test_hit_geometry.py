"""Check the realized Hessian and predictive Fisher against different dense objectives."""
from types import SimpleNamespace
import json
import torch

from hit_accounting import terms
from hit_common import ARMS, BASES, SHAMS
from hit_geometry import Heads, assignments, weighted_covariance
from metric import Batch, Heads as Parent


def fixture():
    torch.manual_seed(88312)
    torch.set_num_threads(1)
    n, width = 95, 13
    parent,live = Parent('cpu'), Heads('cpu')
    max_hessian,max_fisher,max_kl,max_identity=0.,0.,0.,0.
    max_distinction, changes = 0.,0
    for age in range(1,17):
        p = torch.randn(n,width,dtype=torch.float64).softmax(1)
        support = torch.rand(n,width)>.45
        support[0],support[1],support[2]=False,True,False
        support[2,0]=True
        y = torch.randint(width,(n,))
        ix = torch.arange(n)
        hits = support[ix,y]
        pos = torch.zeros_like(support,dtype=torch.long)
        pos[support] = torch.arange(int(support.sum()))
        x = torch.randn(n,width,6,dtype=torch.float64)
        x[:,:,3]=2*x[:,:,0]
        mass = (p*support).sum(1)
        native = p[ix,y]
        panel = SimpleNamespace(features=x[support],mass=mass,row=support.nonzero()[:,0],width=support.sum(1),
            corrected=p[support],native=native,gold_base=native,gold_index=pos[ix,y],hit=hits)
        data = Batch(panel)
        def emit(t):
            table = p*support*torch.exp(x@t)
            return torch.where(support,table*(mass/table.sum(1).clamp_min(1e-50))[:,None],p)
        theta = torch.randn(6,dtype=torch.float64)/8
        q = data.conditional(theta)
        old = emit(theta)
        observed = torch.autograd.functional.hessian(lambda t:-emit(t)[ix,y].log().mean(),theta)
        fisher = torch.autograd.functional.hessian(lambda t:(old*(old.log()-emit(t).log())).sum(1).mean(),theta)
        max_hessian = max(max_hessian,float((observed-weighted_covariance(data,q,hits.double())).abs().max()))
        max_fisher = max(max_fisher,float((fisher-data.geometry(q)[1]).abs().max()))
        max_distinction = max(max_distinction,float((observed-fisher).abs().max()))
        planned,nchanged = assignments(data,age)
        original = hits.clone()
        target = parent.step(data)['adam03']
        measured = live.step(data,target)
        assert nchanged==measured['changed'] and torch.equal(original,hits)
        changes += sum(nchanged.values())
        max_kl = max(max_kl,max(abs(z/target-1) for z in measured['kl'].values()))
        for arm in BASES:
            torch.testing.assert_close(live.theta[arm],parent.theta[arm],atol=1e-13,rtol=0)
        for arm in ARMS:
            t = live.theta[arm]
            preds = data.gold(t)
            assert torch.equal(preds[~hits],native[~hits])
            _,errs = terms(data,data.x@t,preds)
            max_identity = max(max_identity,float(errs.max()))
    assert max_distinction > .01 and max_hessian<1e-11 and max_fisher<1e-11
    assert changes>0 and max_kl<1e-5
    return {'steps':live.age,'observed_hessian_max_abs_error':max_hessian,
            'predictive_fisher_max_abs_error':max_fisher,'max_metric_difference':max_distinction,
            'max_relative_kl_error':max_kl,'changed_sham_hits':changes,'gradient_targets_intact':True,
            'max_accounting_error':max_identity,'native_misses_exact':True,'parent_replay':True}


if __name__ == '__main__':
    print(json.dumps(fixture(),indent=2,allow_nan=False))

"""Check multi-step equivariance against the unmodified parent update on CPU."""
from types import SimpleNamespace
import json
import torch
from metric import Batch, Heads as Parent
from rotation import Heads, EQUIVARIANT, ROTATIONS, solve


def run():
    torch.set_num_threads(1)
    torch.manual_seed(32671)
    parent, live = Parent('cpu'), Heads('cpu')
    largest_error, largest_kl = 0., 0.
    gaps = []
    for _ in range(24):
        n, width = 26, 17
        native = torch.randn(n,width,dtype=torch.float64).softmax(1)
        support = torch.rand(n,width) > .3
        support[0], support[1], support[2] = False, True, False
        support[2,0] = True
        y = torch.randint(width,(n,))
        hit = support[torch.arange(n),y]
        locations = torch.zeros_like(support,dtype=torch.long)
        locations[support] = torch.arange(int(support.sum()))
        mass = (native * support).sum(1)
        gold = native[torch.arange(n),y]
        x = torch.randn(n,width,6,dtype=torch.float64)
        x[:,:,0] *= .05
        x[:,:,3] = x[:,:,1] * 3
        panel = SimpleNamespace(features=x[support],mass=mass,row=support.nonzero()[:,0],
                                corrected=native[support],native=gold,gold_base=gold,
                                gold_index=locations[torch.arange(n),y],hit=hit)
        data = Batch(panel)
        target = parent.step(data)['adam03']
        actual = live.step(data, target)
        largest_kl = max(largest_kl, max(abs(value/target-1) for value in actual.values()))
        for k,base in EQUIVARIANT.items():
            torch.testing.assert_close(live.theta[base],parent.theta[base],rtol=0,atol=1e-14)
            largest_error = max(largest_error,float((live.theta[k]-live.theta[base]).abs().max()))
            torch.testing.assert_close(live.theta[k],live.theta[base],rtol=0,atol=1e-5)
        for k in ROTATIONS:
            gaps.append(float((live.theta[k]-live.theta['diagonal']).norm()))
            value = data.gold(live.theta[k])
            assert torch.equal(value[~hit],gold[~hit])
    assert max(gaps) > .001
    return {'steps':live.age,'largest_equivariant_theta_error':largest_error,
            'largest_direction_error':live.direction_error,'max_relative_kl_error':largest_kl,
            'largest_diagonal_theta_displacement':max(gaps),'exact_misses':True,
            'parent_replay':True,'empty_full_singleton_and_singular':True}


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))

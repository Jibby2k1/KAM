"""Isolate floating-point symmetry breaking from AdamW on exact sign quartets."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import torch
import torch.nn.functional as F

AGES = (0, 1, 2, 4, 8, 16, 32, 64, 96)


def quad_reduce(x):
    return ((x[:, 0] + x[:, 1]) + (x[:, 2] + x[:, 3])).sum(0)


def grouped_gradients(x, y, w, v):
    with torch.no_grad():
        z = x @ w.T
        activation = F.silu(z)
        margin = (activation * v).sum(-1)
        gate = z.sigmoid()
        cotangent = (margin.sigmoid() - (y+1) * .5) / y.numel()
        preactivation = cotangent[...,None] * v * gate * (1 + z * (1-gate))
        dw = quad_reduce(preactivation[...,None] * x[:,:,None,:])
        dv = quad_reduce(cotangent[...,None] * activation)
    return dw, dv


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(prior, seed, scale, accumulation):
    train = prior['gen'](seed+10000,48,.65)
    heldout = prior['gen'](seed+30000,64,2.)
    w,v = prior['start'](seed,'random',scale)
    opt = torch.optim.AdamW([w,v], lr=.03, weight_decay=0.)
    batches = torch.randint(48,(96,12),generator=torch.Generator().manual_seed(seed+40000))
    losses, grads, maximum = {}, {}, 0.
    for age in range(97):
        if age in AGES:
            output = prior['scores'](heldout[0],w,v) * heldout[1]
            losses[age] = {**prior['cohort_stats'](output), 'input_weights_norm':float(w.detach().norm())}
        if age == 96:
            break
        x, y = [array[batches[age]] for array in train]
        opt.zero_grad(set_to_none=True)
        if accumulation == 'stock':
            likelihood = F.softplus(-prior['scores'](x,w,v)*y).mean()
            likelihood.backward()
        else:
            w.grad, v.grad = grouped_gradients(x,y,w,v)
        step_max = max(float(w.grad.abs().max()), float(v.grad.abs().max()))
        maximum = max(maximum, step_max)
        if age in AGES:
            grads[age] = {'input_weight_grad_max':float(w.grad.abs().max()), 'read_grad_max':float(v.grad.abs().max())}
        opt.step()
    return {'seed':seed,'scale':scale,'accumulation':accumulation,'heldout':losses,'sampled_gradients':grads,
            'maximum_parameter_gradient_abs':maximum}


def main(base, output):
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    lock = json.loads((root/'lock.json').read_bytes())
    assert digest(base) == lock['prior_source_sha256']
    assert digest(root/'protocol.json') == lock['protocol_sha256'] and digest(Path(__file__)) == lock['runner_sha256']
    prior=runpy.run_path(str(base))
    parity=[]
    for seed in prior['SEEDS']:
        for scale in (0.,.001,.1):
            w,v=prior['start'](seed,'random',scale)
            x,y=prior['gen'](seed+50000,13,.9)
            reference=torch.autograd.grad(F.softplus(-prior['scores'](x,w,v)*y).mean(),(w,v))
            manual=grouped_gradients(x,y,w,v)
            parity.append(max(float((a-b).abs().max()) for a,b in zip(reference,manual,strict=True)))
    assert max(parity)<1.e-13
    cells=[fit(prior,seed,scale,kind) for seed in prior['SEEDS'] for scale in (0.,1.e-16,1.e-12)
           for kind in ('stock','grouped')]
    grouped_zero=[row for row in cells if row['accumulation']=='grouped' and row['scale']==0]
    assert all(row['maximum_parameter_gradient_abs']==0 and all(
        sample['complete']==sample['input_weights_norm']==0 for sample in row['heldout'].values())
        for row in grouped_zero)
    stock=[row for row in cells if row['accumulation']=='stock' and row['scale']==0]
    result={'protocol':lock['protocol'],'locks_sha256':digest(root/'lock.json'),'generated_only':True,
            'cells':cells,'maximum_nonzero_cross_check_absolute_gradient_difference':max(parity),
            'exact_grouped_zero_stays_zero_all_six':True,
            'stock_zero_any_nonzero_gradient':sum(row['maximum_parameter_gradient_abs']>0 for row in stock),
            'stock_zero_first_weight_gradient_range':[min(r['sampled_gradients'][0]['input_weight_grad_max'] for r in stock),
                                                    max(r['sampled_gradients'][0]['input_weight_grad_max'] for r in stock)],
            'stock_zero_end_complete_total':sum(row['heldout'][96]['complete'] for row in stock),
            'stock_zero_end_complete_denominator':64*len(stock)}
    with output.open('x') as file:
        json.dump(result,file,indent=2,sort_keys=True)
        file.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cells'}))
    print(json.dumps([{**{k:r[k] for k in ('seed','scale','accumulation')},'end':r['heldout'][96]['complete']}
                      for r in cells if r['accumulation']=='grouped']))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('base','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.base,args.output)

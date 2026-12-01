"""Replay one AdamW or SGD update with an exactly zero readout of balanced quarters."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

import numpy as np
import torch


def exact_even_signal(x,y,w):
    z=x@w.T
    response=(.5*z*(.5*z).tanh())*y[...,None]
    return ((response[:,0]+response[:,1])+(response[:,2]+response[:,3])).mean(0)/4


def one_step(prior, seed, d, backend, scale, fit, holdout):
    w,v=prior['start'](seed,d,scale)
    with torch.no_grad():
        v.zero_()
    scores=prior['scores']
    assert torch.count_nonzero(scores(fit[0],w,v))==0
    signal=exact_even_signal(*fit,w.detach())
    g=-.5*signal
    # For scales comfortably above cancellation, cross-check the ordinary objective.
    if scale >= 1.e-3:
        stock=torch.autograd.grad(torch.nn.functional.softplus(-scores(fit[0],w,v)*fit[1]).mean(),(w,v))
        assert torch.count_nonzero(stock[0])==0
        assert torch.allclose(stock[1],g,atol=5e-16,rtol=3e-11)
    params=[w,v]
    optimizer=(torch.optim.SGD(params,lr=.12) if backend=='SGD' else
               torch.optim.AdamW(params,lr=.03,weight_decay=0.,eps=1.e-8))
    w.grad=torch.zeros_like(w)
    v.grad=g.clone()
    original=w.detach().clone()
    expected=-.12*g if backend=='SGD' else -.03*g/(g.abs()+1.e-8)
    optimizer.step()
    assert torch.equal(w,original)
    assert torch.allclose(v,expected,atol=1e-16,rtol=2e-14)
    full=scores(holdout[0],w,v).detach()*holdout[1]
    h=exact_even_signal(*holdout,w.detach())
    projected=full.mean(1)
    assert torch.allclose(projected.mean(),h@v,atol=3e-16,rtol=2e-13)
    return {'seed':seed,'layout':d,'optimizer':backend,'scale':scale,'train_signal_norm':float(signal.norm()),
            'train_parity_gain':float(signal @ v.detach()),'heldout_mean_parity_gain':float(projected.mean()),
            'raw_complete':int((full>0).all(1).sum()),'projected_positive':int((projected>0).sum()),
            'readout_update_discrepancy':float((v.detach()-expected).abs().max()),'heldout_groups':len(full)}


def hash_path(p):
    return sha256(p.read_bytes()).hexdigest()


def main(prior_source,out):
    torch.set_num_threads(1)
    p=Path(__file__).resolve().parent
    protocol=json.loads((p/'protocol.json').read_bytes())
    lock=json.loads((p/'lock.json').read_bytes())
    assert hash_path(prior_source)==lock['prior_source_sha256']
    assert hash_path(p/'protocol.json')==lock['protocol_sha256'] and hash_path(Path(__file__))==lock['runner_sha256']
    prior=runpy.run_path(str(prior_source))
    cells=[]
    for seed in prior['SEEDS']:
        fit=prior['gen'](seed+10000,48,.65)
        held=prior['gen'](seed+90000,64,2.)
        for init in prior['LAYOUTS']:
            for kind in ('SGD','AdamW'):
                for scale in protocol['scales']:
                    cells.append(one_step(prior,seed,init,kind,scale,fit,held))
    slopes={}
    for kind in ('SGD','AdamW'):
        rows=[x for x in cells if x['optimizer']==kind and x['layout']=='paired_oracle']
        median_gain=[median(x['train_parity_gain'] for x in rows if x['scale']==scale) for scale in protocol['scales']]
        m=np.log(median_gain)
        x=np.log(protocol['scales'])
        slopes[kind]={'at_low_scales':float(np.polyfit(x[:4],m[:4],1)[0]),
                      'middle_scales':float(np.polyfit(x[4:7],m[4:7],1)[0])}
    with out.open('x') as f:
        json.dump({'protocol':protocol['protocol'],'run_lock_sha256':hash_path(p/'lock.json'),'cells':cells,
                   'generated_only':True,'same_zero_initial_scores_and_stationary_first_hidden_layer':True,
                   'aligned_measured_log_slopes':slopes},f,indent=2,sort_keys=True)
        f.write('\n')
    print(json.dumps({'zero_initial_scores':len(cells),'gain_slopes':slopes,
                      'raw_vs_projected_at_scale_0.01':{layout:{kind:[sum(r[field] for r in cells if r['layout']==layout and r['optimizer']==kind and r['scale']==.01)
                                                                     for field in ('raw_complete','projected_positive')]
                                                              for kind in ('SGD','AdamW')} for layout in prior['LAYOUTS']}}))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for n in ('prior_source','output'):
        parser.add_argument(n,type=Path)
    opts=parser.parse_args()
    main(opts.prior_source,opts.output)

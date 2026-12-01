"""Measure initialization-scale gradient access to a known two-factor binding rule."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F

FEATURES = 12
WIDTH = 8
SEEDS = (77203, 77207, 77213, 77221, 77223, 77237)
SCALES = (0., 0.0001, 0.01, 0.1)
SIGNAL_SCALES = (0.0001, 0.0005, 0.002, 0.01)
AGES = (0, 1, 8, 32, 96)
TRAIN_STEPS = AGES[-1]
LAYOUTS = ('random', 'paired_random', 'paired_oracle')
DTYPE = torch.float64


def gen(seed, groups, noise):
    rng = torch.Generator().manual_seed(seed)
    nuisance = noise * torch.randn(groups, FEATURES-2, generator=rng, dtype=DTYPE)
    factors = torch.tensor([[1,1],[1,-1],[-1,1],[-1,-1]], dtype=DTYPE)
    cases = torch.cat((factors.expand(groups, -1, -1), nuisance[:,None,:].expand(-1,4,-1)), -1)
    target = (factors[:,0] * factors[:,1]).expand(groups, -1)
    return cases, target


def scores(inputs, weights, output):
    return (F.silu(inputs @ weights.T) * output).sum(dim=-1)


def start(seed, style, scale):
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(WIDTH, FEATURES, dtype=DTYPE, generator=generator)
    read = torch.tensor([.5,.5,-.5,-.5,.25,.25,-.25,-.25], dtype=DTYPE)
    if style in ('paired_random','paired_oracle'):
        if style == 'paired_random':
            basis = torch.linalg.qr(matrix[:2,:].T, mode='reduced').Q.T
        else:
            basis = torch.eye(FEATURES, dtype=DTYPE)[:2]
        plus, minus = basis[0] + basis[1], basis[0] - basis[1]
        # Duplicate the paired read for the lower block to avoid a nuisance first-order term.
        matrix = torch.stack((plus,-plus,minus,-minus,plus,-plus,minus,-minus))
    weights = matrix * (scale * (WIDTH * FEATURES) ** .5 / matrix.norm())
    return torch.nn.Parameter(weights), torch.nn.Parameter(read)


def cohort_stats(curves):
    values = curves.detach()
    return {'complete':int((values > 0).all(1).sum()), 'groups':len(values),
            'marginal':float((values > 0).double().mean()),
            'mean_margin':float(values.mean()), 'loss':float(F.softplus(-values).mean())}


def signals(seed, inputs, y):
    gradients=[]
    for scale in SIGNAL_SCALES:
        W,V=start(seed,'random',scale)
        margin=scores(inputs,W,V)
        signed_target_term=-(.5*y*margin).mean()
        if scale == SIGNAL_SCALES[0]:
            hard=F.binary_cross_entropy_with_logits(margin,(y+1)*.5)
            neutral=F.binary_cross_entropy_with_logits(margin,torch.full_like(y,.5))
            assert torch.allclose(hard-neutral,signed_target_term,atol=1.e-15,rtol=0)
        dW,dV=torch.autograd.grad(signed_target_term,(W,V))
        gradients.append({'scale':scale,'W_norm':float(dW.norm()),'V_norm':float(dV.norm())})
    fits={key:float(np.polyfit(np.log(SIGNAL_SCALES),np.log([a[key] for a in gradients]),1)[0])
          for key in ('W_norm','V_norm')}
    return {'norms':gradients,'fit':fits}


def fit(seed, layout, scale, optimizer, train, ordinary, shift, batches):
    W,V=start(seed,layout,scale)
    params=[W,V]
    assert sum(x.numel() for x in params) == 104
    opt=(torch.optim.SGD(params,lr=.12) if optimizer=='SGD'
         else torch.optim.AdamW(params,lr=.03,weight_decay=0.))
    results={}
    for step in range(TRAIN_STEPS+1):
        if step in AGES:
            with torch.inference_mode():
                results[step]={name:cohort_stats(scores(X,W,V)*y)
                               for name,(X,y) in [('fit',train),('ordinary',ordinary),('shift',shift)]}
        if step < TRAIN_STEPS:
            indexes=batches[step]
            x,y=[array[indexes] for array in train]
            opt.zero_grad(set_to_none=True)
            loss=F.softplus(-scores(x,W,V)*y).mean()
            loss.backward()
            opt.step()
    return {'curve':results,'final_input_weight_norm':float(W.detach().norm())}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main(output):
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    lock=json.loads((root/'lock.json').read_bytes())
    assert digest(root/'protocol.json')==lock['protocol_sha256'] and digest(Path(__file__))==lock['runner_sha256']
    probes=[]
    result=[]
    for seed in SEEDS:
        train=gen(seed+10000,48,.65)
        ordinary=gen(seed+20000,64,.65)
        shift=gen(seed+30000,64,2.0)
        for x,y in (train,ordinary,shift):
            assert torch.equal((x*y[:,:,None]).sum((0,1)),torch.zeros(FEATURES,dtype=DTYPE))
            assert cohort_stats(x[:,:,0]*x[:,:,1]*y)['complete']==len(x)
            assert cohort_stats(torch.zeros_like(y))['complete']==0
        batches=torch.randint(48,(TRAIN_STEPS,12),generator=torch.Generator().manual_seed(seed+40000))
        probes.append({'seed':seed,**signals(seed,*train)})
        for optimizer in ('SGD','AdamW'):
            for layout in LAYOUTS:
                for scale in SCALES:
                    if scale==0 and layout!='random':
                        continue
                    row=fit(seed,layout,scale,optimizer,train,ordinary,shift,batches)
                    result.append({'seed':seed,'optimizer':optimizer,'layout':layout,'scale':scale,**row})
    gradient_pass=all(.9<=item['fit']['W_norm']<=1.1 and 1.8<=item['fit']['V_norm']<=2.2 for item in probes)
    summarized={}
    for optimizer in ('SGD','AdamW'):
        summarized[optimizer]={}
        for layout in LAYOUTS:
            matches=[row for row in result if row['optimizer']==optimizer and row['layout']==layout]
            summarized[optimizer][layout]={scale:{'end_shift_complete_median':median(
                r['curve'][96]['shift']['complete']/64 for r in matches if r['scale']==scale),
                'end_ordinary_complete_median':median(r['curve'][96]['ordinary']['complete']/64 for r in matches if r['scale']==scale)}
                for scale in sorted({r['scale'] for r in matches})}
    payload={'protocol':lock['protocol'],'lock_sha256':digest(root/'lock.json'),'generated_only':True,
             'numeric_dtype':'float64','n_trainable_comparable':104,'same_update_count':96,'gradient_pass':gradient_pass,
             'marginal_random_ties_get_no_credit':True,'gradient_probes':probes,'separate_learning_curves':result,
             'learning_summary':summarized,'control_generated_zero_and_explicit_product_checked':True}
    with output.open('x') as file:
        json.dump(payload,file,indent=2,sort_keys=True)
        file.write('\n')
    print(json.dumps({'gradient_ranges':{key:(min(row['fit'][key] for row in probes),max(row['fit'][key] for row in probes))
                                       for key in ('W_norm','V_norm')},'passes':gradient_pass,'n_fits':len(result),
                      'summary':summarized}))

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)

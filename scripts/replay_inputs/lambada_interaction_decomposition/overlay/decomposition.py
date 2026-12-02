"""Full-vocabulary blinded E200 factor reductions with no tensor on the wire."""
from math import fsum, isfinite

from common import require
from crossover import PARTS

CENTERS=('a','b')
ANCHORS=('aa','bb')
GRID=('aa','ab','ba','bb')
FIELDS=('actual','normalization','residual','residual_rms','residual_linf',
        'leader_changed','actual_greedy_gold','additive_greedy_gold','actual_top_tie','additive_top_tie','same_gold_margin_sign')
FLAGS=set(FIELDS[5:])


def decompose(torch,grid,gold,lock,legacy=None):
    """grid is keyed by slot letter then content letter. Gold is already blinded."""
    shape=grid['aa'].shape
    require(set(grid)==set(GRID) and len(shape)==2 and 0<shape[0] and 1<shape[1]
            and all(z.shape==shape and z.device==gold.device and z.dtype==grid['aa'].dtype for z in grid.values())
            and gold.shape==(shape[0],) and gold.dtype==torch.long,
            'E200 requires aligned finite full-vocabulary target logits')
    require(grid['aa'].dtype in (torch.bfloat16,torch.float64)
            and bool(((gold>=0)&(gold<shape[1])).all()),'unexpected projection precision or invalid gold index')
    gold_col=gold[:,None]
    centered={}
    for key,value in grid.items():
        z=value.to(torch.float64)
        centered[key]=z-z.gather(1,gold_col)
    actual_loss={k:torch.logsumexp(z,dim=1) for k,z in centered.items()}
    checks=torch.stack([actual_loss[k] for k in GRID])
    require(bool(torch.isfinite(checks).all()),'nonfinite blinded natural log partition')
    diff_bound=0.
    if legacy is not None:
        require(set(legacy)==set(GRID) and grid['aa'].dtype==torch.bfloat16,'historical logit precision changed')
        for k in GRID:
            old_nll,old_first=legacy[k]
            require(torch.equal(grid[k].argmax(1),old_first) and torch.equal(centered[k].argmax(1),old_first),
                    'same-logits legacy greedy rule diverged')
            diff_bound=max(diff_bound,float((actual_loss[k]-old_nll.double()).abs().max()))
        require(diff_bound<=lock['float64_to_legacy_float32_nll_max_abs_error'],
                'FP64 gauge-centered and original FP32 legacy NLL differ beyond declared numerical bound')
    decoded={}
    closure=0.
    singles_loss=actual_loss['ab']+actual_loss['ba']
    singles=centered['ab']+centered['ba']
    for base,joint in (('aa','bb'),('bb','aa')):
        add=singles-centered[base]
        observed=centered[joint]
        logadd=torch.logsumexp(add,dim=1)
        i_actual=singles_loss-actual_loss[base]-actual_loss[joint]
        i_norm=singles_loss-actual_loss[base]-logadd
        i_res=logadd-actual_loss[joint]
        r=observed-add
        actual_max,actual_first=observed.max(1)
        add_max,add_first=add.max(1)
        actual_tie=(observed==actual_max[:,None]).sum(1)>1
        add_tie=(add==add_max[:,None]).sum(1)>1
        # Every gold-centered gold score is exactly zero. A positive max is
        # therefore a loss; a zero max is a strict win or tie.
        actual_sign=torch.where(actual_max>0,-1,torch.where(actual_tie,0,1))
        add_sign=torch.where(add_max>0,-1,torch.where(add_tie,0,1))
        fields={'actual':i_actual,'normalization':i_norm,'residual':i_res,
                'residual_rms':r.square().mean(1).sqrt(),'residual_linf':r.abs().max(1).values,
                'leader_changed':actual_first!=add_first,'actual_greedy_gold':actual_first==gold,
                'additive_greedy_gold':add_first==gold,
                'actual_top_tie':actual_tie,'additive_top_tie':add_tie,'same_gold_margin_sign':actual_sign==add_sign}
        require(bool(torch.isfinite(torch.stack([fields[k] for k in FIELDS[:5]])).all())
                and bool((r.gather(1,gold_col)==0).all()),'invalid gauge-centered sufficient statistic')
        closure=max(closure,float((i_actual-(i_norm+i_res)).abs().max()))
        decoded[base]=fields
    reversal=float((decoded['aa']['actual']-decoded['bb']['actual']).abs().max())
    require(max(closure,reversal)<=lock['float64_numerical_max_abs_closure_error'],
            'FP64 decomposition closure or both-axis reversal identity missed')
    return decoded, {'closure_max_abs':closure,'both_axes_reversal_max_abs':reversal,'original_fp32_f64_nll_max_abs':diff_bound}


def serialize(decoded):
    return {k:{q:b.detach().cpu().tolist() for q,b in y.items()} for k,y in decoded.items()}


def historical(nll,pred,b):
    """Preserve geometry.Decoder.evaluate's original FP32-to-Python reduction."""
    values=nll.detach().cpu().tolist()
    compared=(pred==b.gold).detach().cpu().tolist()
    begin=0
    rows=[]
    for size,ctx in zip(b.counts,b.contexts,strict=True):
        end=begin+size
        loss=fsum(values[begin:end])
        hit=sum(compared[begin:end])
        require(isfinite(loss) and loss>=-1e-5,'legacy negative NLL exceeds historical rounding tolerance')
        rows.append({'target_tokens':size,'context_tokens':ctx,'word_nll':max(0.,loss),
                     'greedy_word':int(hit==size),'greedy_tokens':int(hit)})
        begin=end
    require(begin==len(values),'packed E190 targets were lost')
    return rows


def branch(center,k):
    mode=f'center_{center}_slot_{k[0]}_content_{k[1]}'
    require(mode in PARTS,'unregistered E190 blind branch')
    return mode


def suite(dec,b,lock):
    """Keep only one center's four full-vocabulary target rows at a time."""
    old={}
    for mode in ('full','local'):
        scores=dec.logits(b,mode)
        old[mode]=historical(*dec.reduce(scores,b.gold),b)
        del scores
    blind={}
    maxima={'closure_max_abs':0.,'both_axes_reversal_max_abs':0.,'original_fp32_f64_nll_max_abs':0.}
    for center in CENTERS:
        retained={}
        reduced={}
        for k in GRID:
            mode=branch(center,k)
            retained[k]=dec.logits(b,mode)
            reduced[k]=dec.reduce(retained[k],b.gold)
            old[mode]=historical(*reduced[k],b)
        values,bounds=decompose(dec.torch,retained,b.gold,lock,reduced)
        blind[center]=serialize(values)
        for key,delta in bounds.items():
            maxima[key]=max(maxima[key],delta)
        del retained,reduced,values
    rows=[]
    start=0
    for t,ctx in zip(b.counts,b.contexts,strict=True):
        end=start+t
        rows.append({'target_tokens':t,'context_tokens':ctx,
                     'centers':{c:{a:{k:blind[c][a][k][start:end] for k in FIELDS}
                                   for a in ANCHORS}
                                for c in CENTERS}})
        start=end
    require(start==len(blind['a']['aa']['actual']),'per-target sufficient statistic partition differs')
    return old,rows,maxima

"""Aggregate decoder trajectories from verified private cells without re-fitting.

Run python -B audit/decompose.py after receipts.py and reduce.py, or supply
--results DIR --receipts FILE --aggregate FILE --output FILE. The output
contains no run identifiers, hosts, article IDs, per-group or token records.
Python >=3.9, NumPy >=1.22. The separate receipt gate is mandatory.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
PROTOCOL='7f6c19eb1abf8f16f7c062313590b126203707560dd333bb5756453e2bbc24f7'
MANIFEST='3857119c36c13b81d5713b44c87b210873879e5edb3417e1c054fe6886f84dd1'
Q=('dot','silu')
ARMS='NCJRF'
READS='BCLMRS'
AGES=[0,32,128,256,512]
MASKS=['hit','miss','boosted','reduced','rotated','miss_active']
SLICES={
    'all':'Every scored next token.',
    'hit':'The observed target has positive probability under the fixed memory M.',
    'miss':'M assigns the observed target zero probability.',
    'boosted':'The longest match L gives the target more probability than one-token copy C.',
    'reduced':'L gives the target less probability than C, including zero.',
    'rotated':'Rotating longest slots changes the probability of the observed target under M.',
    'miss_active':'There is a preceding match, but M misses the target. The memory weight a is positive.',
    'miss_no_slot':'No preceding slot matches the current token. The memory weight a is zero.',
    'long_changed':'The target probability under L differs from C, in either direction.',
    'hit_equal':'The target is a hit and its probabilities under L and C agree.',
    'hit_unrotated':'The target is a hit and rotation leaves its probability unchanged.'
}
PARTITIONS={
    'all':[['hit','miss'],['boosted','reduced','hit_equal','miss_active','miss_no_slot']],
    'miss':[['miss_active','miss_no_slot']],
    'hit':[['long_changed','hit_equal'],['rotated','hit_unrotated']],
    'long_changed':[['boosted','reduced']]
}
# The sign summaries use a numerical tie zone far below the decision threshold.
ZERO=1e-8


def check(condition,message):
    if not condition:
        raise ValueError(message)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def close(a,b,atol,label):
    residual=float(np.max(np.abs(np.subtract(a,b))))
    check(np.isfinite(residual) and residual<=atol,f'{label} discrepancy {residual:g}')
    return residual


def validated_inputs(args):
    rec=load(args.receipts)
    agg=load(args.aggregate)
    check(rec['allow_reduction'] is True and rec['status']=='verified','receipt gate')
    check(rec['manifest_sha256']==sha(args.results/'INPUT.sha256')==MANIFEST and
          rec['inputs']['PROTOCOL.md']==agg['protocol']==PROTOCOL,'study seal')
    check(rec['primary_cells']==list(range(8)) and rec['repeat_cell']==8 and rec['repeat_of']==0
          and len(rec['jobs'])==9,'primary and repeat inventory')
    check(agg['seeds']==list(range(8301,8309)) and agg['ages']==rec['ages']==AGES and
          agg['readers']==list(READS) and agg['training']==list(ARMS) and agg['queries']==list(Q)
          and agg['family']==18 and agg['draws']==24000,'aggregate axes')
    cells=[]
    for i,job in enumerate(rec['jobs']):
        name=f'cell_{i}.npz'
        f=args.results/name
        check(job['cell']==i and job['seed']==8301+i%8 and
              job['files'][name]==agg['files'][name]==sha(f),'cell seal')
        with np.load(f,allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        if i<8:
            cells.append(data)
        else:
            check(data.keys()==cells[0].keys() and all(
                x.shape==cells[0][k].shape and x.dtype==cells[0][k].dtype and
                x.tobytes()==cells[0][k].tobytes() for k,x in data.items()),'repeat')
    return rec,agg,cells


def unpack(panel,receipt,agg,cells):
    # Leading axes of detail are seed, query, training arm and checkpoint.
    # Last two axes are fixed target subset and sum type.
    total=receipt['targets']
    check(total==agg['targets']==dict(held=98304,joss=164288)[panel],'panel denominator')
    check(receipt['groups']==agg['groups']==dict(held=384,joss=227)[panel],'panel groups')
    n=cells[0]['n_'+panel]
    check(int(n.sum())==total and np.all(n>0) and
          all(np.array_equal(c['n_'+panel],n) for c in cells),'group counts')
    detail=np.stack([c['detail_'+panel] for c in cells])
    grouped=np.stack([c[panel] for c in cells])
    check(detail.shape==(8,2,5,5,6,8) and grouped.shape==(8,2,5,5,6,len(n)), 'dimensions')
    check(np.isfinite(detail).all() and np.isfinite(grouped).all(),'finite scores')
    check(np.all(detail[:,:,:,0]==detail[:,:,0:1,0]),'identical within-query initial outputs')
    t={k:detail[...,j,:] for j,k in enumerate(MASKS)}
    for k in MASKS:
        check(np.all(t[k][...,0]==receipt['count_by_mask'][k]),k+' denominator')
    t['all']=t['hit']+t['miss']
    t['miss_no_slot']=t['miss']-t['miss_active']
    t['long_changed']=t['boosted']+t['reduced']
    t['hit_equal']=t['hit']-t['long_changed']
    t['hit_unrotated']=t['hit']-t['rotated']
    t={k:t[k] for k in SLICES}
    sizes={}
    for k,x in t.items():
        count=x[0,0,0,0,0]
        check(0<count<=total and count==int(count) and np.all(x[...,0]==count),k+' shared count')
        sizes[k]=int(count)
        check(np.all(x[...,1:]>=0) and np.all(x[...,1]<=count+1e-8),k+' sums')
    check(sizes['all']==total,'complete coverage')
    for k,splits in PARTITIONS.items():
        for split in splits:
            close(sum(t[z] for z in split),t[k],1e-7,'partition '+k)
    for key in ['miss','miss_active','miss_no_slot']:
        x=t[key]
        close(x[...,1],sizes[key],1e-8,'unit responsibility on '+key)
        expected=0. if key=='miss_no_slot' else receipt['absent_target_penalty_sum_nats']
        close(x[...,3:7]-x[...,2:3],expected,1e-7,'absent memory cost '+key)
    close(t['hit_equal'][...,3:5],t['hit_equal'][...,5:6],1e-7,'long unchanged')
    close(t['hit_unrotated'][...,5],t['hit_unrotated'][...,6],1e-7,'rotation unchanged')
    grouping=close(t['all'][...,2:],grouped.sum(-1),1e-7,'grouped vs hit plus miss')
    residual=0.
    for iq,q in enumerate(Q):
        for ix,x in enumerate(ARMS):
            for ia,age in enumerate(AGES):
                for iy,y in enumerate(READS):
                    v=t['all'][:,iq,ix,ia,2+iy]/total
                    a=agg['scores'][q][x][str(age)][y]
                    residual=max(residual,close(v,a['seed_nll'],1e-10,'seed NLL'),
                                 close(v.mean(),a['nll'],1e-10,'mean NLL'))
                    close(np.exp(v.mean()),a['ppl'],1e-8,'perplexity')
    return t,sizes,dict(max_regroup_error_summed_nats=grouping,max_aggregate_error_nll=residual)


def vector(x):
    return np.round(x,12).tolist()


def totals(t,q,arm,reader):
    return t[:,Q.index(q),ARMS.index(arm),:,2+READS.index(reader)]


def contrast(t,sizes,left,right):
    """The signed loss saving is comparator minus candidate for every paired seed."""
    out={}
    absolute={}
    for k,rows in t.items():
        paired=1000.*(totals(rows,*right)-totals(rows,*left))
        conditional=paired/sizes[k]
        contribution=paired/sizes['all']
        absolute[k]=contribution
        out[k]=dict(conditional=vector(conditional.mean(0)),per_total=vector(contribution.mean(0)),
                    positive_seeds=(conditional>ZERO).sum(0).tolist(),
                    negative_seeds=(conditional< -ZERO).sum(0).tolist())
    for k,splits in PARTITIONS.items():
        for split in splits:
            close(sum(absolute[z] for z in split),absolute[k],1e-8,'paired savings '+k)
    return out,absolute['all'][:,-1]


def panel_report(panel,receipt,agg,cells):
    t,sizes,errors=unpack(panel,receipt,agg,cells)
    means={}
    savings={}
    endpoints={}
    for q in Q:
        means[q]={}
        savings[q]={}
        def record(a,b):
            out,final=contrast(t,sizes,(q,*a),(q,*b))
            label=a+'_vs_'+b
            savings[q][label]=out
            endpoints[q+'_'+label]=final
        for x in ARMS:
            means[q][x]={}
            for k,rows in t.items():
                # Every seed sees exactly the same target masks.
                z=rows[:,Q.index(q),ARMS.index(x)].mean(0)/sizes[k]
                means[q][x][k]=dict(r=vector(z[:,1]),**{y:vector(z[:,2+i]) for i,y in enumerate(READS)})
            for y in 'BCRS':
                record(x+'M',x+y)
            record(x+'L',x+'C')
            if x!='N':
                for y in 'BM':
                    record(x+y,'N'+y)
            if x in 'JF':
                for other in 'CR':
                    record(x+'M',other+'M')
        record('JM','FM')
    savings['between_queries']={}
    for x in 'JF':
        k='silu_'+x+'M_vs_dot_'+x+'M'
        savings['between_queries'][k],endpoints[k]=contrast(t,sizes,('silu',x,'M'),('dot',x,'M'))
    residual=0.
    def compare(name,item):
        v=endpoints[name]
        return max(close(v,item['seeds'],1e-8,name+' seed contrasts'),
                   close(v.mean(),item['mean'],1e-8,name+' average'))
    status={}
    for name,item in agg['tests'].items():
        residual=max(residual,compare(name,item))
        # Retain the preregistered decision only for complete endpoints.
        # The intervals come from the separate grouped bootstrap, never from slices.
        v=endpoints[name]
        lo,hi=item['adjusted']
        result=('pass' if lo>1 and min(v)>0 else 'loss' if hi< -1 and max(v)<0 else 'unresolved')
        check(result==item['status'],name+' classification')
        status[name]=result
    check(len(status)==18 and len(agg['descriptive'])==8,'comparison inventory')
    for name,item in agg['descriptive'].items():
        residual=max(residual,compare(name,item))
    errors['max_aggregate_error_millinats']=residual
    gates={q+'_'+x:all(status[f'{q}_{x}M_vs_{y}']=='pass' for y in ('NM','CM','RM',x+'B'))
           for q in Q for x in 'JF'}
    inc={x:gates['silu_'+x] and status[f'silu_{x}M_vs_dot_{x}M']=='pass' for x in 'JF'}
    key='decision' if panel=='held' else 'sensitivity_pattern'
    check(agg[key]==dict(joint=gates,nonlinear_increment=inc),'registered decision')
    return dict(targets=sizes['all'],groups=agg['groups'],counts=sizes,means=means,savings=savings,
                reconciliation=errors,**{key:agg[key]})


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--results',type=Path,default=STUDY.parents[1]/'results'/STUDY.name)
    args.add_argument('--receipts',type=Path,default=HERE/'receipts.json')
    args.add_argument('--aggregate',type=Path,default=HERE/'AGG.json')
    args.add_argument('--output',type=Path,default=HERE/'TRAJECTORY.json')
    args=args.parse_args()
    rec,agg,cells=validated_inputs(args)
    result=dict(ages=AGES,training_labels=[age*4096 for age in AGES],paired_seeds=8,
                protocol_sha256=PROTOCOL,aggregate_sha256=sha(args.aggregate),
                training=dict(N='Native likelihood',C='One-token copy mixture',J='Joint M likelihood',
                              R='Rotated mixture',F='M gradient with a 0.5 floor on native responsibility'),
                readers=dict(B='Bare',C='One-token copy',L='Longest match',
                             M='Equal mix of copy and longest',R='Equal mix of copy and rotated longest',
                             S='Equal mix after shifting the continuations'),
                slices=SLICES,partitions=PARTITIONS,
                interpretation=[
                    'Every array follows ages in optimizer steps. Same targets and eight paired fits at every age. The exact repeat is excluded.',
                    'means[query][training][slice] gives mean NLL in nats per slice target by reader and the mean r under M.',
                    'r = (1-a)p / ((1-a)p + aM) for the observed target. This held-out diagnostic is unclamped even for F. It is not a logged training weight.',
                    'savings[query][candidate_vs_comparator][slice] pairs training then reader letters. JM_vs_CM compares J and C training through the same M reader.',
                    'Positive means lower loss for the candidate. Conditional savings use millinats per slice target. Per_total savings use millinats per all targets and add only within a listed partition.',
                    'Positive and negative seed counts use a tie tolerance of 1e-8 millinats per slice target. They are descriptive.',
                    'Masks refer to observed target probabilities under the fixed reader. A change of the full predictive distribution need not change the target probability.',
                    'All slices, off-endpoint trajectories and JOSS patterns are descriptive. Only the registered full Web endpoint contrasts carry decision criteria.',
                    'Masks overlap outside the specified partitions. Slice sums lack per-group records, so the grouped bootstrap cannot be repeated on them.',
                    'The responsibility trajectory is compatible with many mechanisms. It does not establish causal mediation or an information-theoretic optimum.'
                ])
    for panel in ('held','joss'):
        result[panel]=panel_report(panel,rec['panels'][panel],agg[panel],cells)
    payload=json.dumps(result,allow_nan=False,separators=(',',':'))+'\n'
    if args.output.exists():
        check(args.output.read_text()==payload,'different aggregate already present')
    else:
        with args.output.open('x') as f:
            f.write(payload)
    print('Trajectory audit passed.',sha(args.output))
    for p in ('held','joss'):
        print(p,result[p]['reconciliation'])
        for q in Q:
            for x in 'JF':
                s=result[p]['savings'][q][x+'M_vs_NM']
                print(p,q,x,'trajectory',s['all']['per_total'],'final',
                      {k:s[k]['per_total'][-1] for k in ('hit','miss','miss_active','miss_no_slot')})


if __name__=='__main__':
    main()

"""Verify all fits, gate held access, and compute paired quartet inference."""
from argparse import ArgumentParser
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from model_e301 import parameter_pin
from run_e301 import cells,digest,lock,make,measure,peak,read,read_canary,require,runtime,score,seal,summarize
from source_e301 import fit_development_source,held_source,modify,panel,panel_pin


def full_metrics_valid(values,groups):
    rates=('equality_accuracy','equality_strict','first_accuracy','first_strict','equality_tie_rate','first_tie_rate')
    return (values['quartets_per_task']==groups and all(math.isfinite(values[k]) and 0<=values[k]<=1 for k in rates)
            and all(math.isfinite(values[k]) and values[k]>=0 for k in ('equality_nll','first_nll')))


def completed(p,a,canary):
    receipts={}
    actual={path.name for path in a.work.iterdir() if path.is_dir() and path.name.startswith('cell-')}
    require(actual=={f'cell-{i:02d}' for i in range(len(cells(p)))},'missing or extra fit cells')
    for i,(seed,arm) in enumerate(cells(p)):
        w=a.work/f'cell-{i:02d}'; receipt=w/'receipt.json'
        q=read(receipt)
        require((q['study'],q['terminal_status'],q['plan_sha256'],q['canary_sha256'],q['seed'],q['arm'],q['cell']) ==
            (p['study'],'complete',a.plan_pin,a.canary_pin,seed,arm,i),'terminal fit identity differs')
        d=canary['source']
        require(q['updates']==p['updates'] and q['labels_seen']==64*p['updates'] and q['optimizer']==p['optimizer'] and
                q['runtime']==canary['runtime'] and q['held_opened'] is False and
                q['fit_tape_sha256']==d['fit'][str(seed)]['sha256'] and
                q['development_source_sha256']=={k:x['sha256'] for k,x in d['development'].items()} and
                q['stored_parameters']==canary['initialization']['parameters'][arm] and
                q['shared_initialization_sha256']==canary['initialization']['paired'][str(seed)]['shared_sha256'],
                'matched source, model, runtime or optimizer receipt differs')
        require([t['age'] for t in q['trajectory']]==p['ages'],'checkpoint trajectory incomplete')
        require(math.isfinite(q['process_wall_seconds']) and 0<q['process_wall_seconds']<=p['runtime']['fit_process_seconds'], 'run violates fit wall bound')
        prior=-1.
        for t in q['trajectory']:
            age=t['age']
            require(math.isfinite(t['train_elapsed_seconds']) and t['train_elapsed_seconds']>prior,'invalid effective training clock')
            prior=t['train_elapsed_seconds']
            require(t['checkpoint_file']==f'checkpoint-{age:04d}.pt' and digest(w/t['checkpoint_file'])==t['checkpoint_sha256'],
                   'checkpoint hash or conventional name differs')
            require(sorted(t['development'])==['48','80'],'development width coverage changed')
            for width,others in t['development'].items():
                require(all(full_metrics_valid(others[mode],d['development'][width]['groups'])
                        for mode in ('full','query_only')),'nonfinite/incomplete development metrics')
                require(others['query_only']['equality_strict']==0.0 and others['query_only']['equality_accuracy']==0.5 and
                        others['query_only']['first_accuracy']==0.5,'query-only quartet invariance failed')
                require(len(others['projection'])==p['model']['n_layers'] and
                        all(row['fixed_sdpa_score_scale']==p['model']['sdpa_scale'] and
                                all(math.isfinite(x) for x in row.values()) for row in others['projection']),
                        'projection geometry records incomplete')
        receipts[(seed,arm)]={'receipt':q,'sha256':digest(receipt),'dir':w}
    return receipts


def competence(p,receipts):
    rule=p['competence']
    required=['wide-affine','wide-qk-silu','bank-affine','bank-qk-silu']
    by_seed={}
    for seed in p['paired_seeds']:
        row={}
        for arm in required:
            score0=receipts[(seed,arm)]['receipt']['trajectory'][-1]['development']['48']['full']
            row[arm]={'first_accuracy':score0['first_accuracy'],'equality_strict':score0['equality_strict'],
                      'passes':score0['first_accuracy']>=rule['first_accuracy'] and score0['equality_strict']>=rule['strict_equality_accuracy']}
        row['same_seed_passes']=all(result['passes'] for result in row.values())
        by_seed[str(seed)]=row
    n=sum(row['same_seed_passes'] for row in by_seed.values())
    return {'rows':by_seed,'same_paired_seeds_passing':n,'held_release':n>=rule['paired_seeds'],'frozen_endpoint':p['updates']}


def receipt_map(known):
    return {f'{seed}:{arm}':value['sha256'] for (seed,arm),value in known.items()}


def readout_brackets(p,known):
    """Choose each comparison's common observed elapsed support without interpolation."""
    out={}
    for seed in p['paired_seeds']:
        items={arm:known[(seed,arm)]['receipt']['trajectory'] for arm in p['arms']}
        seconds=min(path[-1]['train_elapsed_seconds'] for path in items.values())
        equal_time={}
        for arm,path in items.items():
            before=max((t for t in path if t['train_elapsed_seconds']<=seconds),key=lambda t:t['age'])
            after=min((t for t in path if t['train_elapsed_seconds']>=seconds),key=lambda t:t['age'])
            equal_time[arm]={name:{'age':t['age'],'observed_training_wall_seconds':t['train_elapsed_seconds'],
                'width_48_full':t['development']['48']['full'],'width_80_full':t['development']['80']['full']} for name,t in [('before',before),('after',after)]}
        out[str(seed)]={'common_elapsed_reference_seconds':seconds,'training_clock_brackets':equal_time}
    return out


def development(p,a,known):
    result={'study':p['study'],'plan_sha256':a.plan_pin,'canary_sha256':a.canary_pin,'terminal_receipts_sha256':receipt_map(known),
            'decision':competence(p,known),'held_scores_or_wire_opened':False,
            'measured_time_age_brackets':readout_brackets(p,known),
            'overall_fit_process_wall_seconds':{f'{seed}:{arm}':v['receipt']['process_wall_seconds'] for (seed,arm),v in known.items()},
            'development_trajectory':{f'{seed}:{arm}':[{'age':t['age'],'modes':t['development'],'train_elapsed_seconds':t['train_elapsed_seconds'],
                 'training_segment':t['training_segment'],'training_memory':t['training_memory'],'development_timing':t['development_timing']}
                 for t in v['receipt']['trajectory']] for (seed,arm),v in known.items()}}
    return seal(a.output,result)


def signed_array(raw,name):
    if name=='strict':
        return raw['correct'][:,:4].all(1).astype(np.float64)
    if name.endswith('accuracy'):
        columns=slice(None,4) if name.startswith('equality') else slice(4,None)
        return raw['correct'][:,columns].mean(axis=1)
    columns=slice(None,4) if name.startswith('equality') else slice(4,None)
    return raw['nll'][:,columns].mean(axis=1,dtype=np.float64)


def boot(p,matrix,seed_offset=0):
    draws=p['primary']['bootstrap_draws']; seed=p['primary']['bootstrap_seed']+seed_offset
    rng=np.random.default_rng(seed)
    n,q=matrix.shape
    results=[]
    for start in range(0,draws,64):
        batch=min(draws-start,64)
        select_seed=rng.integers(n,size=(batch,n))
        select_group=rng.integers(q,size=(batch,q))
        results.append(matrix[select_seed[:,:,None],select_group[:,None,:]].mean((1,2)))
    values=np.concatenate(results)
    low,high=np.quantile(values,[0.025,0.975])
    return {'difference':float(matrix.mean()),'interval_95':[float(low),float(high)],'paired_fits':n,'groups_per_fit':q,
            'draws':draws,'seed_effects':matrix.mean(1).tolist(),'favorable_seed_count':int((matrix.mean(1)>0).sum())}


def primary(p,raw,role):
    def series(arm):
        return np.stack([signed_array(raw[(seed,arm,role,'full')],'strict') for seed in p['paired_seeds']])
    wide=series('wide-qk-silu')-series('wide-affine')
    bank=series('bank-qk-silu')-series('bank-affine')
    results={'wide_both_silu_minus_affine':boot(p,wide),'bank_both_silu_minus_affine':boot(p,bank),
             'bank_minus_wide_difference_in_differences':boot(p,bank-wide),
             'wide_q_only_minus_affine':boot(p,series('wide-q-silu')-series('wide-affine')),
             'bank_q_only_minus_affine':boot(p,series('bank-q-silu')-series('bank-affine'))}
    for key in ('wide_both_silu_minus_affine','bank_both_silu_minus_affine'):
        x=results[key]
        x['prespecified_gate_passed']=role=='held_novel:80' and x['difference']>=p['primary']['minimum_strict_gain'] and x['interval_95'][0]>0 and x['favorable_seed_count']>=p['primary']['minimum_favorable_seeds']
    return results


def descriptive_interventions(p,raw,roles):
    metrics=('strict','equality_accuracy','first_accuracy','equality_nll','first_nll')
    out={}
    for role in roles:
        out[role]={}
        for arm in p['arms']:
            comparisons={'sham_minus_target':('sham','target')}
            if arm.startswith('bank-'):
                comparisons['full_minus_bank_clamp']=('full','bank_clamp')
            for label,(left,right) in comparisons.items():
                result={}
                for metric in metrics:
                    diffs=[float((signed_array(raw[(seed,arm,role,left)],metric)-signed_array(raw[(seed,arm,role,right)],metric)).mean()) for seed in p['paired_seeds']]
                    result[metric]={'seed_effects':diffs,'paired_mean':sum(diffs)/len(diffs)}
                out[role].setdefault(arm,{})[label]=result
    return out


def held_cost(p,r):
    modes={'wide':3,'bank':4}
    d=p['data']; cfg=p['runtime']
    groups=d['held_novel_repeats_per_pair']*24+d['held_familiar_repeats_per_pair']*84
    estimated=len(p['paired_seeds'])*sum(modes[a.split('-',1)[0]]*sum(t['wall_seconds'] for t in r['canary'][a]['eval_32_quartets'].values())*groups/32 for a in p['arms'])
    return cfg['time_headroom']*estimated+cfg['closeout_headroom_seconds']


def held(p,a,known,canary):
    require(digest(a.dev_release)==a.dev_pin,'development release identity differs')
    authority=read(a.dev_release)
    require(authority['plan_sha256']==a.plan_pin and authority['canary_sha256']==a.canary_pin and
            authority['terminal_receipts_sha256']==receipt_map(known) and authority['decision']==competence(p,known) and
            authority['held_scores_or_wire_opened'] is False and authority['decision']['held_release'] is True,'development has not authorized held role')
    require(held_cost(p,canary)<=p['runtime']['held_wall_seconds']-60,'canary projection exceeds held scope')
    require(not a.output.exists(),'held result already exists')
    rt=runtime(p,'cuda')
    accepted,registry=fit_development_source(p)
    require(accepted==canary['source'],'preexisting role census changed')
    source=held_source(p,registry)
    panels={name:panel(p,name.split(':')[0],int(name.split(':')[1])) for name in source}
    require(all(panel_pin(*item)==source[name]['sha256'] for name,item in panels.items()),'held composition not reproducible')
    raw={}; timing={}; table={}; time0=monotonic()
    for (seed,arm),values in known.items():
        m=make(p,seed,arm,'cuda')
        final=values['receipt']['trajectory'][-1]
        cp=values['dir']/final['checkpoint_file']
        require(digest(cp)==final['checkpoint_sha256'],'terminal checkpoint differs after verification')
        restored=torch.load(cp,map_location='cpu',weights_only=True)
        m.load_state_dict(restored,strict=True)
        require(parameter_pin(m)==final['tensors_sha256'],'loaded terminal tensors differ')
        torch.cuda.reset_peak_memory_stats()
        cid=f'{seed}:{arm}'; table[cid]={}; timing[cid]={}
        for role,(x,y) in panels.items():
            table[cid][role]={}; timing[cid][role]={}
            modes=['full','target','sham']+(['bank_clamp'] if arm.startswith('bank-') else [])
            for mode in modes:
                inputs=modify(x,y,'full' if mode=='bank_clamp' else mode)
                out,clocks=measure('cuda',lambda:score(m,inputs,y,'cuda',clamp=(mode=='bank_clamp')))
                require(monotonic()-time0<=p['runtime']['held_wall_seconds']-50 and max(peak('cuda').values())<=p['runtime']['memory_bytes_max'],
                        'held application wall or memory gate failed')
                key=seed,arm,role,mode
                raw[key]=out
                table[cid][role][mode]=summarize(out)
                timing[cid][role][mode]=clocks
        timing[cid]['memory']=peak('cuda')
    score_summary={role:primary(p,raw,role) for role in panels}
    result={'study':p['study'],'scope':'generated exact complete quartets, familiar aliases with held combination and context roles',
            'plan_sha256':a.plan_pin,'canary_sha256':a.canary_pin,'development_sha256':a.dev_pin,
            'held_sources':source,'full_distinct_development_fit_and_held_wires':len(registry),'native_dataset_use':False,
            'runtime':rt,'primary_contrast_scope':'novel width 80 only','primary_and_descriptive_contrasts':score_summary,
            'per_seed':table,'paired_interventions':descriptive_interventions(p,raw,panels),'eval_timing':timing,
            'elapsed_wall_seconds':monotonic()-time0,'projected_held_wall_from_generated_canary':held_cost(p,canary)}
    return seal(a.output,result)


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ('plan-pin','canary-pin'):
        parser.add_argument('--'+name,required=True)
    for name in ('canary','work','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('phase',choices=('development','held'))
    parser.add_argument('--dev-release',type=Path)
    parser.add_argument('--dev-pin')
    args=parser.parse_args()
    p=lock(args.plan_pin)
    canary=read_canary(p,args.canary,args.canary_pin,args.plan_pin)
    known=completed(p,args,canary)
    if args.phase=='development':
        require(args.dev_pin is None and args.dev_release is None,'development must not read held authority')
        print(development(p,args,known))
    else:
        require(args.dev_release is not None and args.dev_pin is not None,'sealed development authority required')
        print(held(p,args,known,canary))


if __name__=='__main__':
    main()

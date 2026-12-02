"""Owner compare on original E441 MultiRC inventories after independent blind score seals."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np

from stage_e446 import (PROTOCOL, STUDY, approved_fit, bounds, expected_arms, need, old_open,
                        parent_modules, stable_rank, verify_stage)


ROLES=('official-development','official-test')
DRAWS=20_000
SEED=446091
METHODS=('full_true','rank16_true','hybrid','full_permuted')


def query_rank(role,opts,args,spec,ancestor,parent):
    p,g,c,io,m,e=parent
    parent_rank=old_open(args,role,opts,spec,ancestor,parent)
    folder=opts['rank']
    c.ensure_dir(folder,{'rank.safe.json','ranking.private.npz'})
    x=c.safe(folder/'rank.safe.json',opts['rank_sha256'])
    need(x['study']==STUDY and x['role']==role and x['protocol_sha256']==PROTOCOL
         and x['stage_sha256']==args.stage_sha256 and x['selection_sha256']==args.selection_sha256
         and x['e441_selection_sha256']==args.e441_selection_sha256
         and x['e441_rank_receipt_sha256']==opts['parent_rank_sha256'] and x['e437_handoff_sha256']==args.handoff_sha256
         and x['candidate_occurrences']==parent_rank.rank['candidates'] and x['endpoints']==parent_rank.rank['rows']
         and x['original_frozen_cosine_bitwise'] is True and x['no_gold_opened'] is True
         and x['inherited_role_pins']==parent_rank.rank['blind_artifacts'] and x['states']==expected_arms(parent),
         'e446-rank-paired-release-and-complete-candidate-identities')
    raw=io.read_bytes(folder/'ranking.private.npz',x['score_data_sha256'],c.CAP)
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        offsets,values,ranks=(z[k] for k in ('candidate_indptr','scores','ranked_ordinals'))
        need(len(z.files)==3 and set(z.files)=={'candidate_indptr','scores','ranked_ordinals'},'e446-owner-score-abi')
    need(offsets.dtype==np.int64 and np.array_equal(offsets,parent_rank.offsets) and np.isfinite(values).all()
         and values.dtype==np.float64 and ranks.dtype==np.int32
         and values.shape==ranks.shape==(len(expected_arms(parent)),x['candidate_occurrences'])
         and np.array_equal(stable_rank(values,offsets,parent),ranks),'e446-independent-score-stable-rank-replay')
    return g.Rated(x,values,ranks,offsets),parent_rank


def method_vectors(rated,old,keys,parent):
    p,g,c,io,m,e=parent
    current,capacity=g.vectors(rated,keys)
    previous,capacity_old=g.vectors(old,keys)
    need(np.array_equal(capacity,capacity_old),'e446-identical-reference-gold-capacity')
    true16=[i for i,r in enumerate(e.arms()) if r['arm']=='true']
    hybrid=next(i for i,r in enumerate(e.arms()) if r['arm']=='hybrid')
    methods={'full_true':{metric:v[:1] for metric,v in current.items()},
             'rank16_true':{metric:v[true16] for metric,v in previous.items()},
             'hybrid':{metric:v[hybrid:hybrid+1] for metric,v in previous.items()},
             'full_permuted':{metric:v[1:] for metric,v in current.items()}}
    return methods,capacity


def aggregate(data,capacity,draws=DRAWS,seed=SEED):
    size=len(capacity)
    need(size>0 and type(draws) is int and draws>1,'e446-component-bootstrap-denominator')
    rng=np.random.Generator(np.random.PCG64(seed))
    cluster=rng.multinomial(size,np.full(size,1./size),size=draws)/size
    fits=rng.multinomial(5,np.full(5,.2),size=draws)/5.
    comparisons={}
    for other in METHODS[1:]:
        stats={}
        for metric,v in data['full_true'].items():
            null=data[other][metric]
            need(v.shape==(1,size) and null.shape==((1 if other=='hybrid' else 5),size)
                 and np.isfinite(v).all() and np.isfinite(null).all(),'e446-fixed-model-and-fit-seed-coordinate')
            paired=v-null
            resampled=cluster@paired.T
            fixed=resampled.mean(axis=1)
            crossed=None if other=='hybrid' else (resampled*fits).sum(axis=1)
            q=lambda x:[float(w) for w in np.quantile(x,[.025,.975])]
            stats[metric]={'mean_difference':float(paired.mean()),'paired_component_95':q(fixed),
                           'crossed_component_comparator_seed_95':None if crossed is None else q(crossed),
                           'per_comparator_fit_difference':None if other=='hybrid' else paired.mean(axis=1).tolist()}
        comparisons[other]=stats
    def lower(method,metric):
        stats=comparisons[method][metric]
        return (stats['crossed_component_comparator_seed_95'] or stats['paired_component_95'])[0]
    checks={other:bool(comparisons[other]['strict_exclusive']['mean_difference']>=.05
                       and lower(other,'strict_exclusive')>0 and lower(other,'joint3')>-.03)
             for other in ('rank16_true','hybrid')}
    checks['full_permuted']=bool(lower('full_permuted','strict_exclusive')>0)
    methods={method:{'mean':{metric:float(v.mean()) for metric,v in one.items()},
                     'fits':1 if method in ('full_true','hybrid') else 5}
             for method,one in data.items()}
    return {'components':size,'questions':2*size,'paired_draws':draws,'pcg64_seed':seed,'method_metrics':methods,
            'full_true_minus':comparisons,'descriptive_checks':checks,'all_descriptive_checks_passed':all(checks.values()),
            'original_test_independent_source_gate_passed':False,'reference_support_union_at3':int((capacity<=3).sum()),
            'reference_support_union_at5':int((capacity<=5).sum())}


def flags(cli,prefix):
    for name in ('rank','parent-rank','labels','twins','tokens'):
        cli.add_argument(f'--{prefix}-{name}',type=Path)
    for name in ('rank-sha256','parent-rank-sha256'):
        cli.add_argument(f'--{prefix}-{name}')


def options(args,role):
    prefix='dev' if role==ROLES[0] else 'test'
    opt={name:getattr(args,prefix+'_'+name) for name in ('rank','rank_sha256','parent_rank','parent_rank_sha256',
                                                        'labels','twins','tokens')}
    need(all(z is not None for z in opt.values()),'e446-explicit-owner-role-split')
    return opt


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--scope',choices=('dev','test','pooled'),required=True)
    for name in ('handoff','e441-selection','selection','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    for name in ('handoff-sha256','stage-sha256','e441-selection-sha256','selection-sha256'):
        cli.add_argument('--'+name,required=True)
    for prefix in ('dev','test'):
        flags(cli,prefix)
    a=cli.parse_args()
    try:
        verify_stage(a.stage_sha256)
        parent=parent_modules()
        p,g,c,io,m,e=parent
        spec=c.handoff(a.handoff,a.handoff_sha256)
        prior=bounds(parent,spec,a.handoff_sha256,a)
        selected,_=approved_fit(a,prior,parent,matrices=False)
        roles=ROLES if a.scope=='pooled' else (ROLES[0 if a.scope=='dev' else 1],)
        opts={role:options(a,role) for role in roles}
        sealed={r:query_rank(r,opts[r],a,spec,prior,parent) for r in roles}
        approved={r:g.open_key(r,opts[r],spec,sealed[r][1]) for r in roles}
        seen=set()
        for _,groups,_ in approved.values():
            need(seen.isdisjoint(groups),'e446-no-publisher-assessment-components-overlap')
            seen.update(groups)
        prepared=[method_vectors(*sealed[role],approved[role][0],parent) for role in roles]
        combined={method:{metric:np.concatenate([u[0][method][metric] for u in prepared],axis=1)
                          for metric in prepared[0][0][method]} for method in METHODS}
        result=aggregate(combined,np.concatenate([x[1] for x in prepared]))
        pins={r:{'e446_rank_receipt_sha256':opts[r]['rank_sha256'],'e441_rank_receipt_sha256':opts[r]['parent_rank_sha256'],
                 **approved[r][2]} for r in roles}
        report={'study':STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,'scope':a.scope,
                'e437_handoff_sha256':a.handoff_sha256,'e441_selection_sha256':a.e441_selection_sha256,
                'e446_selection_sha256':a.selection_sha256,'role_pins':pins,'safe_aggregate_only':True,
                'original_immutable_E441_native_scores':True,'owner_label_open_after_both_rank_and_fit_seals':True,
                'selected_ridge':selected['selected_ridge'],'states_spectra':selected['states'],
                'all_optimization_certificates_passed':True,'inference_runtimes_measured':False,**result}
        io.fresh_owner(a.output)
        print(io.write_new(a.output/'aggregate.safe.json',io.encode(report)))
    except (OSError,KeyError,TypeError,ValueError,RuntimeError,OverflowError) as err:
        safe=str(err)
        raise SystemExit(safe if safe.startswith('e446-') else 'e446-owner-custody-assessment') from None


if __name__=='__main__':
    main()

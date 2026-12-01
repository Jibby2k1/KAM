"""Check E183's public aggregate, optimum certificates and fixed decisions."""
from hashlib import sha256
from math import isclose
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
EARLY='early_post_switch_expected_nll'
LATE='late_retained_expected_nll'


def read(f):
    return json.loads((HERE/f).read_bytes())


def digest(f):
    return sha256((HERE/f).read_bytes()).hexdigest()


def need(condition,reason):
    if not condition:
        raise ValueError(reason)


def main():
    files=sorted(p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    need((HERE/'SHA256SUMS').read_text().splitlines()==[f'{digest(f)}  {f}' for f in files],'package files differ')
    plan=read('design.json'); reg=read('receipts/design-lock.json')
    dev=read('receipts/fit-development-summary.json'); held=read('receipts/held-outcome.json'); audit=read('receipts/independent-readback.json')
    need(reg['before_fixture_fit_dev_and_held_generation'] and reg['fixed_ridge_and_gates']
         and all(digest(p)==h for p,h in reg['source_sha256'].items()) and dev['input_pins']==held['input_pins']
         and dev['input_pins']['study']==reg['source_sha256'],'preregistered input changed')
    need(held['fit_dev_sha256']==dev['original_private_fit_dev_sha256']==audit['fit_dev_sha256']
         and dev['fit_params_sha256']==held['fit_params_sha256']==audit['frozen_weights_sha256']
         and digest('receipts/held-outcome.json')==audit['held_sha256'],'result custody differs')
    need((dev['fit_count'],dev['development_count'],held['complete_panel']['episodes'])==(192,64,128)
         and held['complete_panel']['scheduled_switches']==held['complete_panel']['retained']==64
         and dev['status']=='held_authorized' and not dev['held_generated'] and dev['failures']==[] and held['held_overlap_count']==0
         and {'fit_episode_ids_private','development_episode_ids_private'}.isdisjoint(dev) and audit['same_fitted_weights_no_refit'],
         'data custody differs')
    ranks=0
    for rows in (*dev['fit_geometry'].values(),held['held_geometry']):
        for by_seed in rows.values():
            for d in by_seed.values():
                eig=d['eigenvalues_descending']
                need(len(eig)==4 and sum(x>eig[0]*plan['rank_relative_cutoff'] for x in eig)==d['rank']==d['svd_rank']==4
                     and all(d['gates'].values()),'rank gate differs')
                ranks+=1
    need(ranks==18,'rank coverage differs')
    certs=0
    for seed,arms in dev['optimization_certificates'].items():
        for arm,d in arms.items():
            checked=audit['gradient_readback'][seed][arm]
            need(d['certificate_passed'] and d['scalars']==32 and d['fit_rows']==192*79
                 and 0<=d['gradient_l2']<=plan['gradient_norm_limit'] and 0<=d['suboptimality_bound']<=plan['objective_suboptimality_limit']
                 and isclose(d['suboptimality_bound'],d['gradient_l2']**2/(2*plan['ridge_lambda']),rel_tol=1e-14)
                 and abs(checked['gradient_l2']-d['gradient_l2'])<=2e-15 and abs(checked['objective']-d['objective_fit'])<=1e-13,
                 'global optimum certificate differs')
            certs+=1
    need(certs==6 and audit['held_metrics_and_intervals_verified']==42 and audit['max_held_metric_delta_abs']<=2e-12,'independent check differs')
    contrasts=held['paired_contrasts']; means=held['expected_metrics']
    for name,entry in contrasts.items():
        a,b=name.split(' minus ')
        for metric,d in entry.items():
            need(isclose(d['delta'],means[a][metric]-means[b][metric],abs_tol=1e-12)
                 and d['positive_checkpoints']==sum(v>0 for v in d['checkpoint_deltas'])
                 and d['negative_checkpoints']==sum(v<0 for v in d['checkpoint_deltas']),'paired aggregation differs')
    gap,retain=(contrasts['route minus dense'][m] for m in (EARLY,LATE))
    dense=contrasts['dense minus frozen'][EARLY]; route=contrasts['route minus frozen'][EARLY]
    effect=plan['minimum_early_effect_nats']; cap=plan['noninferiority_upper_nats']; k=plan['minimum_checkpoint_directions']
    good=lambda r:r['delta']<=-effect and r['ci95'][1]<0 and r['negative_checkpoints']>=k
    criteria={'dense_gap_early':gap['delta']>=effect and gap['ci95'][0]>0 and gap['positive_checkpoints']>=k,
              'absolute_dense_gain_early':good(dense),'retained_dense_noninferior':retain['ci95'][0]>=-cap}
    expected={'dense_predictive_utility_gate':all(criteria.values()),'dense_criteria':criteria,'absolute_route_gain_early':good(route),
              'both_windows_equivalent':all(x['ci95'][0]>=-cap and x['ci95'][1]<=cap for x in (gap,retain))}
    need(expected==held['decision'],'prespecified decision differs')
    print('E183 public hashes, six optimum certificates, eighteen rank checks and paired decisions verified.')


if __name__=='__main__':
    main()

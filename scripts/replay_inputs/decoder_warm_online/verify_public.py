"""Verify E185 hashes, admission, equal-budget geometry and prespecified conclusions."""
from hashlib import sha256
from math import isclose
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
E='early_post_switch_expected_nll'
L='late_retained_expected_nll'


def load(path):
    return json.loads((ROOT/path).read_bytes())


def digest(path):
    return sha256((ROOT/path).read_bytes()).hexdigest()


def check(ok,reason):
    if not ok: raise ValueError(reason)


def main():
    paths=sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    check((ROOT/'SHA256SUMS').read_text().splitlines()==[f'{digest(path)}  {path}' for path in paths],'package hash changed')
    q=load('receipts/pre-held-summary.json'); h=load('receipts/held-outcome.json'); a=load('receipts/independent-readback.json')
    plan=load('design.json'); lock=load('receipts/design-lock.json')
    check(lock['before_fixture_hold_generation'] and lock['strong_zero_reference_and_effect_gates_frozen']
          and all(digest(p)==h for p,h in lock['source_sha256'].items()) and q['source_pins']==h['input_pins']
          and q['source_pins']['study']==lock['source_sha256'],'frozen input changed')
    check(q['fixture_episodes']==8 and 'fixture_ids_private' not in q and not q['held_generated'] and q['status']=='held_authorized'
          and q['original_private_preheld_sha256']==h['preheld_sha256']==a['preheld_receipt_sha256']
          and digest('receipts/held-outcome.json')==a['held_receipt_sha256'],'outcome custody changed')
    check(h['held_source']['episodes']==a['held_episodes']==128 and h['held_source']['retained']==h['held_source']['scheduled_switches']==64
          and h['held_overlap_count']==0 and h['analytic_emissions_used_only_after_feature_predictions'],
          'held coverage or leakage guard changed')
    fixture=q['fixture']
    check(fixture['exact_enumeration_error']<=1e-12 and all(fixture[k] for k in ('count_prefix_guard_exact','future_pad_exact','warm_and_zero_pending_label_exact')),
          'causality fixture changed')
    work=h['online_matched_work']; check(work['local_scalars']==32 and work['online_arms_per_checkpoint']==4 and work['actual_updates_per_online_arm_per_checkpoint']==128*79,
                                       'matched online budget differs')
    ranks=0
    for seed,branches in h['geometry'].items():
        for arm,r in branches.items():
            ranks+=1
            check(r['rank']==r['svd_rank']==4 and all(r['gates'].values())
                  and max(h['parity_checks'][seed][arm].values())<=plan['first_or_reference_probability_atol'],'held rank or predictor parity changed')
    check(ranks==6 and a['paired_metrics_verified']==154 and a['max_absolute_aggregate_difference']<=2e-12 and a['no_refitting'],
          'independent readback scope changed')
    inp=h['paired_contrasts']; means=h['means']; effect=plan['minimum_early_effect_nats']; cap=plan['noninferiority_upper_nats']; k=plan['minimum_checkpoint_directions']
    for name,by in inp.items():
        for key,r in by.items():
            if name=='gap interaction':
                expected=means['route-warm'][key]-means['dense-warm'][key]-means['route-zero'][key]+means['dense-zero'][key]
            else:
                a,b=name.split(' minus '); expected=means[a][key]-means[b][key]
            check(isclose(r['delta'],expected,abs_tol=1e-12) and r['positive']==sum(x>0 for x in r['per_checkpoint'])
                  and r['negative']==sum(x<0 for x in r['per_checkpoint']),'paired result arithmetic differs')
    gains={}
    def gain(x): return x['delta']<=-effect and x['ci95'][1]<0 and x['negative']>=k
    for arm in ('route','dense'):
        x=inp[arm+'-warm minus '+arm+'-zero']
        tests={'early_absolute_gain':gain(x[E]),'retained_noninferior':x[L]['ci95'][1]<=cap}
        gains[arm]={'checks':tests,'passed':all(tests.values())}
    zero=inp['route-zero minus dense-zero'][E]; warm=inp['route-warm minus dense-warm']; strong=inp['route-warm minus dense-zero']
    joint={'route_within_feature_passes':gains['route']['passed'],
           'zero_dense_gap_replicated':zero['delta']>=effect and zero['ci95'][0]>0 and zero['positive']>=k,
           'early_gap_interaction':gain(inp['gap interaction'][E]),
           'warm_route_early_noninferior_to_warm_dense':warm[E]['ci95'][1]<=cap,
           'warm_route_retained_noninferior_to_warm_dense':warm[L]['ci95'][1]<=cap,
           'warm_route_early_noninferior_to_zero_dense':strong[E]['ci95'][1]<=cap,
           'warm_route_retained_noninferior_to_zero_dense':strong[L]['ci95'][1]<=cap}
    check(h['decisions']=={'within_feature':gains,'joint_gates':joint,'joint_gap_recovery':all(joint.values())},'decision gate changed')
    print('E185 exact artifact hashes, held rank, online work, all paired metrics and fixed decisions verified.')


if __name__=='__main__':
    main()

"""Verify the E181 source stop and both prospective geometry failures."""
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_bytes())


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    names = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    need((ROOT/'SHA256SUMS').read_text().splitlines()==[f'{digest(n)}  {n}' for n in names], 'package hash differs')
    q=load('receipts/development-summary.json')
    check=load('receipts/independent-dev-readback.json')
    plan=load('design.json')
    lock=load('receipts/design-lock.json')
    patch=load('receipts/serialization-recovery-lock.json')
    need(lock['before_fixture_dev_and_held_generation'] and lock['rank_four_fixed_from_prior_development_spectra']
         and lock['initial_frozen_attempt_sha256']==digest('receipts/design-lock-initial-path-error.json')
         and patch['geometry_and_outcome_rules_unchanged'] and patch['same_locked_development_seed_reused'], 'stage history changed')
    need(q['input_pins']['current']==lock['source_sha256'] and q['input_pins']['e179_source_stop']==plan['e179_development_qualification_sha256'],
         'ancestry differs')
    for registry in (lock,patch):
        need(all(digest(n)==s for n,s in registry['source_sha256'].items()), 'source pin differs')
    need(q['original_private_development_sha256']==check['development_qualification_sha256'] and q['development_count']==64
         and 'development_identities_private' not in q and q['status']=='development_source_stop'
         and not (q['held_generated'] or check['held_generated'] or check['map_sealed']) and q['map_sha256'] is None
         and check['original_partial_json_prefix_preserved'], 'stop or custody differs')
    fixture=q['fixture']
    need(all(fixture[k] for k in ('count_pending_label_exact','head_pending_label_exact','frozen_suffix_and_padding_exact'))
         and fixture['count_independent_enumerator_max_abs']<=1e-12
         and all(max(v.values())<=plan['maximum_trajectory_error'] for v in fixture['transport'].values())
         and 0<q['projected_held_seconds']<=plan['profile_limit_sec'], 'fixture or timing differs')
    failures=[]
    observed=0
    for seed,arms in q['development_geometry'].items():
        for branch,g in arms.items():
            ratios=[]
            for flavor in ('native','conditioned'):
                s=g[flavor]; eig=s['eigenvalues_increasing']
                need(len(eig)==4 and eig==sorted(eig) and all(isfinite(x) for x in eig) and eig[0]>0, 'invalid spectrum')
                need(sum(x>eig[-1]*plan['rank_relative_cutoff'] for x in eig)==s['rank']==s['svd_rank']==4, 'rank differs')
                ratios.append(eig[0]/eig[-1]); observed+=1
            svd=check['independently_verified_rank_4_and_failed_gates'][seed][branch]
            ratio=ratios[1]/ratios[0]
            need(svd['rank']==4 and isclose(svd['raw_min_max_ratio'],ratios[0],rel_tol=1e-8)
                 and isclose(svd['improvement'],ratio,rel_tol=1e-8)
                 and isclose(g['condition_improvement'],ratio,rel_tol=1e-12), 'condition ratio differs')
            gates=g['gates']
            need(gates['spectral_separation']==(min(ratios)>=plan['minimum_rank_separation'])
                 and gates['meaningful_concentration_change']==(ratio>=plan['minimum_development_spectral_ratio_improvement'])
                 and all(passed for name,passed in gates.items() if name not in ('spectral_separation','meaningful_concentration_change')),
                 'gate differs')
            failures.extend({'seed':seed,'branch':branch,'gate':name} for name,passed in gates.items() if not passed)
    need(observed==12 and failures==q['failures']==[
        {'seed':'658639','branch':'route','gate':'spectral_separation'},
        {'seed':'658663','branch':'dense','gate':'meaningful_concentration_change'}], 'fixed source gate record differs')
    print('E181 hashes, twelve rank-four streams, repair custody, and both geometry stops verified.')


if __name__=='__main__':
    main()

"""Check the aggregate and source commitments for the E179 rank-gate stop."""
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
    need((ROOT / 'SHA256SUMS').read_text().splitlines() == [f'{digest(n)}  {n}' for n in names], 'package changed')
    q = load('receipts/development-summary.json')
    independent = load('receipts/independent-dev-readback.json')
    lock = load('receipts/design-lock.json')
    plan = load('design.json')
    need(lock['before_fixture_dev_and_held_generation'] and lock['retained_and_absolute_primary_gates_frozen']
         and q['input_pins']['current'] == lock['source_sha256']
         and all(digest(n) == s for n, s in lock['source_sha256'].items()), 'preregistered source changed')
    need(q['original_private_development_sha256'] == independent['development_qualification_sha256']
         and q['development_count'] == independent['source_episodes'] == plan['dev']['episodes'] == 64
         and 'development_identities_private' not in q and not q['held_generated'] and q['map_sha256'] is None
         and independent['no_held_or_map_seal'] and q['status'] == 'development_source_stop', 'source stage or custody differs')
    need(q['projected_held_seconds'] <= plan['profile_limit_sec'] and q['elapsed_seconds'] <= plan['hard_limit_sec'], 'runtime gate differs')
    f = q['fixture']
    need(f['count_pending_label_exact'] and f['head_pending_label_exact'] and f['frozen_suffix_and_padding_exact']
         and f['count_independent_enumerator_max_abs'] <= 1e-12
         and all(max(x.values()) <= plan['maximum_trajectory_error'] for x in f['transport'].values()), 'generated fidelity differs')
    failures=[]
    for seed, arms in q['development_geometry'].items():
        for branch, check in arms.items():
            rr = {}
            for name in ('native', 'conditioned'):
                obs = check[name]
                eig = obs['eigenvalues_increasing']
                need(len(eig) == 8 and eig == sorted(eig) and all(isfinite(e) for e in eig) and eig[-1] > 0, 'bad covariance receipt')
                rank = sum(e > eig[-1]*plan['rank_relative_cutoff'] for e in eig)
                need(rank == obs['rank'] == obs['svd_rank'], 'rank receipt differs')
                rr[name] = rank
                if name == 'native':
                    found = independent['native_geometry'][seed][branch]
                    need(found['rank'] == rank and isclose(found['weakest_over_largest'], eig[0]/eig[-1], rel_tol=1e-8), 'SVD rank or ratio differs')
            need(check['gates']['native_rank'] == (rr['native'] == 8), 'native gate differs')
            need(check['gates']['conditioned_rank'] == (rr['conditioned'] == 8), 'conditioned gate differs')
            need(all(passed for name, passed in check['gates'].items() if name not in ('native_rank','conditioned_rank')), 'other geometry gate differs')
            failures.extend({'seed': seed, 'branch': branch, 'gate': name} for name, passed in check['gates'].items() if not passed)
    exact = q['development_geometry']['658639']['route']['native']['eigenvalues_increasing']
    need(exact[0]/exact[-1] == 9.96275971440098e-9, 'specific cutoff ratio changed')
    need(failures == q['failures'] == [{'seed':'658639','branch':'route','gate':'native_rank'}], 'stop condition differs')
    print('E179 package and exact rank-cutoff stop verified, with held generation closed.')


if __name__ == '__main__':
    main()

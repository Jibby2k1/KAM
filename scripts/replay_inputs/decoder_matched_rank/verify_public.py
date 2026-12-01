"""Check the E173 public aggregate, decisions, custody and SHA-256 manifest."""
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
import json

PACKAGE = Path(__file__).resolve().parent
EARLY = 'early_post_switch_expected_nll'
LATE = 'late_retained_expected_nll'
BRANCHES = ('route', 'dense')
REDUCED = ('pca8', 'random8')
BASES = {'pca': 'pca8', 'random': 'random8'}


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def digest(name):
    return sha256((PACKAGE / name).read_bytes()).hexdigest()


def load(name):
    return json.loads((PACKAGE / name).read_bytes())


def verify_geometry(phase, records, n, plan):
    verify(len(records) == 3 and all(set(by) == set(BRANCHES) for by in records.values()), 'geometry roster differs')
    count = 0
    for seed_branches in records.values():
        for stats in seed_branches.values():
            verify(set(stats) == {'native'} | set(BASES), 'unexpected projection roster')
            for tag in BASES:
                item = stats[tag]
                values = item['eigenvalues_descending']
                verify(len(values) == 8 and all(isfinite(e) for e in values) and values == sorted(values, reverse=True),
                       'projected spectrum is malformed')
                verify(sum(e > values[0] * plan['rank_relative_cutoff'] for e in values) == item['rank'] == 8,
                       'projected numerical rank changed')
                verify(item['row_count'] == n * 79 and item['below_norm_floor_rows'] == 0
                       and isclose(sum(values), 1.0, abs_tol=1e-12)
                       and isclose(sum(values)**2 / sum(e*e for e in values), item['participation_ratio'], rel_tol=1e-12),
                       'row accounting or participation ratio changed')
                limits = {'orthogonality_max_abs': plan['orthogonality_atol'],
                          'raw_covariance_max_abs': plan['covariance_atol'],
                          'raw_subspace_roundtrip_max_abs': plan['covariance_atol'],
                          'svd_spectrum_max_abs': plan['covariance_atol']}
                if phase == 'held':
                    limits.update({'orthogonal_head_roundtrip_max_abs': plan['trajectory_atol'],
                                   'orthogonal_probability_max_abs': plan['trajectory_atol']})
                verify(all(0 <= item[name] <= limit for name, limit in limits.items()), 'geometry fidelity changed')
                count += 1
    verify(count == 12, 'rank-eight coverage differs')
    return count


def verify_contrasts(held, plan):
    means = held['means']
    stats = held['paired_contrasts']
    arm_names = {f'{style}-{branch}' for style in ('full32', *REDUCED) for branch in BRANCHES}
    verify(set(means) == arm_names | {'frozen', 'exact-count'}, 'comparator roster changed')
    expected = {'held_rank_8_everywhere': True}
    margin, cap = plan['difference_floor_nats'], plan['noninferiority_upper_nats']
    for style, key in zip(('full32', *REDUCED), ('full32_gap_replicated', 'pca8_residual_gap', 'random8_residual_gap')):
        for metric in (EARLY, LATE):
            result = stats[f'{style} route-dense'][metric]
            center = means[f'{style}-route'][metric] - means[f'{style}-dense'][metric]
            verify(isclose(result['delta'], center, abs_tol=1e-12), 'paired contrast is inconsistent')
            verify(result['positive_seed_count'] == sum(x > 0 for x in result['seed_deltas']) == 3,
                   'frozen checkpoint directions changed')
        early = stats[f'{style} route-dense'][EARLY]
        expected[key] = early['delta'] >= margin and early['ci95'][0] > 0 and early['positive_seed_count'] >= 2
    for arm in arm_names | {'frozen'}:
        for metric in (EARLY, LATE):
            verify(isclose(stats[f'{arm} minus exact-count'][metric]['delta'], means[arm][metric] - means['exact-count'][metric], abs_tol=1e-12),
                   'count comparator is inconsistent')
            if arm != 'frozen':
                verify(isclose(stats[f'{arm} minus frozen'][metric]['delta'], means[arm][metric] - means['frozen'][metric], abs_tol=1e-12),
                       'frozen comparator is inconsistent')

    def gain(name):
        x = stats[name][EARLY]
        return x['delta'] <= -margin and x['ci95'][1] < 0

    ni = {m: stats['pca8 route-dense'][m]['ci95'][1] <= cap for m in (EARLY, LATE)}
    interaction = gain('pca8 route-dense interaction vs full32')
    expected.update({'pca8_early_and_retained_noninferiority': ni, 'pca8_gap_reduction_gate': interaction,
                     'pca8_qualified_closure': expected['full32_gap_replicated'] and all(ni.values()) and interaction,
                     'pca8_absolute_route_improvement': gain('pca8-route minus full32'),
                     'reduced_early_gain_vs_frozen': {f'{style}-{branch}': gain(f'{style}-{branch} minus frozen')
                                                     for style in REDUCED for branch in BRANCHES}})
    verify(held['decisions'] == expected, 'prespecified decisions changed')
    return expected


def main():
    files = ('PROTOCOL.md', 'README.md', 'design.json', 'receipts/design-lock.json',
             'receipts/development-summary.json', 'receipts/held-outcome.json', 'receipts/independent-aggregate-check.json',
             'replay.py', 'run_e173.py', 'verify_public.py')
    verify((PACKAGE / 'SHA256SUMS').read_text().splitlines() == [f'{digest(name)}  {name}' for name in files],
           'package manifest differs')
    plan = load('design.json')
    lock = load('receipts/design-lock.json')
    dev = load('receipts/development-summary.json')
    held = load('receipts/held-outcome.json')
    audit = load('receipts/independent-aggregate-check.json')
    verify(lock['before_fixture_dev_and_held_generation'] and not lock['dev_reads_outcome_labels_for_fit'],
           'source seal changed')
    verify(all(digest(name) == fp for name, fp in lock['source_sha256'].items())
           and dev['input_commitments']['current'] == lock['source_sha256']
           and held['input_commitments'] == dev['input_commitments'], 'frozen code or model commitments changed')
    verify(digest('receipts/design-lock.json') == audit['design_lock_sha256']
           and held['development_qualification_sha256'] == dev['original_private_development_sha256'] == audit['qualification_sha256']
           and digest('receipts/held-outcome.json') == audit['held_sha256']
           and dev['private_map_sha256'] == held['projection_seal_sha256'], 'custody edges changed')
    cohort = held['cohort']
    verify(dev['status'] == 'held_authorized' and not dev['held_generated'] and dev['gate_failures'] == []
           and dev['development_overlap_count'] == held['held_overlap_count'] == 0
           and 'development_episode_commitments_private' not in dev
           and dev['development_episodes'] == plan['dev']['episodes'] == 64
           and cohort['episodes'] == plan['held']['episodes'] == 128
           and cohort['scheduled_switches'] == cohort['retained'] == 64, 'development/held accounting differs')
    verify(dev['declared_scalar_budgets'] == held['scalar_budgets'] == {'full32': 256, 'reduced8': 64}, 'budget changed')
    fixture = dev['fixture']
    verify(all(fixture[x] for x in ('count_prequential_future_guard_exact', 'unseen_suffix_and_padding_exact',
                                     'predict_before_update_exact', 'full32_update_replay_exact'))
           and 0 <= fixture['count_enumeration_max_abs'] <= 1e-12
           and held['first_prediction_exact_frozen'] and held['held_full32_exact_e163_update'], 'causal fidelity differs')
    counts = {'development': verify_geometry('dev', dev['development_geometry'], 64, plan),
              'held': verify_geometry('held', held['held_geometry'], 128, plan)}
    verify(counts == audit['geometry_coverage'] and verify_contrasts(held, plan) == audit['decisions'],
           'independent aggregate receipt differs')
    print('E173 checksums, all 24 rank-eight streams, frozen and count comparisons, and prespecified decisions verified.')


if __name__ == '__main__':
    main()

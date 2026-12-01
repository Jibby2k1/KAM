#!/usr/bin/env python3
"""Verify the public E160 evidence and derive the count-only summary with the standard library."""
import argparse
import difflib
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source'
RECEIPTS = ROOT / 'receipts'
MODES = ('reference', 'reference-canonical', 'shifted-native', 'shifted-canonical')
CANONICAL = ('reference-canonical', 'shifted-canonical')
ARCHITECTURES = ('kam', 'dot')
PINS = {
    'source/stage-v1/SHA256SUMS': '6212494f5f2129fa989644d292fa5f2d7855008f1bf2c761fc03af190ed2e63a',
    'source/held-repair-v2/SHA256SUMS': '23f5eb839f617e3593d923f80c9e38edc5c45802af20a4e6d3abce9c3844ee94',
    'source/fit_public_projection.py': '45df0947b782678d920868a7f081c87fb56cdce620bf7d32d2601cfa6e46972b',
    'source/retry_audit.py': 'afa17ee9fabd83670e30d4637430e1395506d46e092b62d9cd24e8e91635e8ea',
    'receipts/accounting.txt': '6b6381f85372648ae812f74061260337a7347e4740cb3927cde69105bb8cc5aa',
    'receipts/fit-public-projection.json': '9f150ec68e4bb33409e4416a20df9e454f2e02a85f48e125ed72cb69a88bd66e',
    'receipts/held-aggregate.json': 'c8985d6aa3520615edd9f3f985ca3699db090a300376e97a1059c9f003e67ea3',
    'receipts/retry-audit.json': '6af08c68318161a33421cef1364aecb7a10169d4e8e1323724c8ea37e8f503a7',
    'receipts/remote-anchor-preflight.jsonl': '4195c8744fb54ade08e6b3ff072766cbce007ed75fc310e392fbe1e06bfa45a4',
    'receipts/slurm-raw-index-mapping.txt': 'c7798a5148ebd47413c0c05f31f53011314645d2a398d14db5678d97e293a9fc',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(path):
    return json.loads(path.read_bytes())


def check_tree(root):
    manifest = root / 'SHA256SUMS'
    entries = {path: digest for digest, path in (r.split() for r in manifest.read_text().splitlines())}
    assert len(entries) == 34
    expected = set(entries) | {'SHA256SUMS'}
    assert {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()} == expected
    for path, digest in entries.items():
        assert not (root / path).is_symlink() and sha(root / path) == digest, path
    return entries


def check_sources():
    reference = SOURCE / 'stage-v1'
    repaired = SOURCE / 'held-repair-v2'
    for rel, digest in PINS.items():
        assert sha(ROOT / rel) == digest, rel
    initial = check_tree(reference)
    retry = check_tree(repaired)
    assert set(initial) == set(retry)
    assert {name for name in initial if initial[name] != retry[name]} == {'runner.py'}
    before = (reference / 'runner.py').read_text().splitlines()
    after = (repaired / 'runner.py').read_text().splitlines()
    changes = [line for line in difflib.unified_diff(before, after, n=0) if line[:1] in ('+', '-')][2:]
    assert changes == [
        '+    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\\n"',
        '-        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)',
        '-        out.write("\\n")',
        '+        out.write(content)',
        '-    return (abs(star) >= threshold and (lo > 0 or hi < 0) and agree >= min_seeds)',
        '+    return bool(abs(star) >= threshold and (lo > 0 or hi < 0) and agree >= min_seeds)',
    ]
    transport = data(RECEIPTS / 'source-transport-audit.json')
    for stage in (reference, repaired):
        row = transport[stage.name]
        assert row['manifest_sha256'] == sha(stage / 'SHA256SUMS')
        assert row['source_files_including_manifest'] == 35
        assert row['transport_source_files_equal_byte_for_byte'] is True
    for archived, repeated in [('fixture-cpu-factorial.json', 'independent-factorial-cpu.json'),
                               ('runner-fixture-cpu.json', 'independent-runner-cpu.json')]:
        assert (reference / archived).read_bytes() == (RECEIPTS / repeated).read_bytes()
    return reference


def check_source_seals(stage, protocol):
    source_preparation = stage / 'source-preparation-counts.json'
    prepared = data(source_preparation)
    assert prepared['protocol_sha256'] == sha(stage / 'protocol.json')
    assert prepared['prior_verified_token_interval_overlaps'] == 0
    assert prepared['cross_split_exact_windows'] == prepared['cross_split_normalized_books'] == 0
    assert prepared['fit_development_held_books_pairwise_disjoint'] is True
    assert prepared['natural_rows_exported_to_public'] == 0
    for role in ('fit', 'development', 'held'):
        assert prepared['panels'][role]['rows'] == protocol['panels'][role]
    assert prepared['panels']['fit']['distinct_books'] >= protocol['minimum_training_books']
    for role in ('development', 'held'):
        assert prepared['panels'][role]['distinct_books'] == protocol['panels'][role]
    snapshots, tape = map(json.loads, (RECEIPTS / 'remote-anchor-preflight.jsonl').read_text().splitlines())
    assert snapshots['anchor_manifest_sha256'] == sha(stage / 'anchors.json')
    assert snapshots['snapshots_matched'] == len(data(stage / 'anchors.json')['anchors']) == 6
    assert tape['stage_source_preparation_sha256'] == sha(source_preparation)
    assert tape['checked'] is True and tape['exact_cross_panel_window_collisions'] == 0
    assert tape['anchor_tapes'] == 3 and tape['source_window_overlap_with_anchor_fit'] == 0
    assert tape['observed_prepared_windows'] == sum(protocol['panels'][r] for r in ('fit', 'development', 'held'))
    assert tape['retention_windows'] == protocol['panels']['retention']


def scheduled(path):
    rows = {}
    for line in path.read_text().splitlines():
        if not line:
            continue
        job, state, elapsed, account, exit_code, tres = line.split('|')
        hours, minutes, seconds = map(int, elapsed.split(':'))
        assert job not in rows and 'gres/gpu=1' in tres.split(',')
        assert account == 'joel.harley'
        rows[job] = {'state': state, 'exit': exit_code, 'gpu_s': 3600 * hours + 60 * minutes + seconds}
    return rows


def check_fit_scheduler(fits, jobs):
    mapping = {}
    for line in (RECEIPTS / 'slurm-raw-index-mapping.txt').read_text().splitlines():
        display, raw, state, elapsed, account, exit_code, restarts, submit, start, end = line.split('|')
        assert state == jobs[display]['state'] == 'COMPLETED'
        assert account == 'joel.harley' and exit_code == jobs[display]['exit'] == '0:0' and restarts == '0'
        hours, minutes, seconds = map(int, elapsed.split(':'))
        assert 3600 * hours + 60 * minutes + seconds == jobs[display]['gpu_s']
        assert submit <= start <= end
        suffix = display.split('_')[-1]
        mapping[f'{raw}_{suffix}'] = display
    assert len(mapping) == len(fits) == 3 and set(mapping) == set(fits.values())
    return {seed: mapping[raw] for seed, raw in fits.items()}


def passes(row, threshold, signs):
    lo, hi = row['paired_ci95']
    mean = row['mean']
    return abs(mean) >= threshold and (lo > 0 or hi < 0) and sum(
        n * mean > 0 for n in row['delta_per_seed']) >= signs


def close(x, y):
    assert math.isclose(x, y, rel_tol=0.0, abs_tol=1e-12), (x, y)


def check_fit(stage, spec, fit, held):
    seeds = list(map(str, spec['seeds']))
    ages = list(map(str, spec['ages']))
    assert fit['fit_only_no_held_open'] is True
    assert fit['data_seal_sha256'] == held['data_seal_sha256']
    assert fit['fit_group_seal_sha256'] == held['fit_group_seal_sha256']
    assert set(fit['by_seed']) == set(seeds)
    assert fit['by_seed'][seeds[0]]['train_schedule_sha256'] != fit['by_seed'][seeds[1]]['train_schedule_sha256']
    anchors = data(stage / 'anchors.json')['anchors']
    results = {}
    for arm in ARCHITECTURES:
        gains = []
        geometries = []
        for seed in seeds:
            row = fit['by_seed'][seed]['arms'][arm]
            assert row['origin_snapshot_sha256'] == anchors[f'{seed}-{arm}']['snapshot_sha256']
            assert row['fidelity']['origin'] is True and row['commissioning']['origin'] is True
            assert set(row['modes']) == set(MODES)
            assert all(set(v['scores']) == set(ages) for v in row['modes'].values())
            assert all(all(v.values()) for v in row['commissioning']['parity'].values())
            ref = row['modes']['reference']['scores']
            for mode in CANONICAL:
                assert row['fidelity']['canonical_trajectory'][mode] == dict.fromkeys(ages, True)
                assert row['modes'][mode]['scores'] == ref
                assert all(all(num == 0 for k, num in census.items() if k != 'rows')
                           for census in row['paired_route_census_by_age'][mode].values())
            gains.append(ref[ages[0]]['nll'] - ref[ages[-1]]['nll'])
            diag = row['diagnostics']
            assert diag['reference_step_l2'] > 0 and diag['treatment_step_l2'] > 0
            assert 0 < diag['treatment_step_cosine'] < 1
            assert diag['probe_targets'] == spec['width']
            assert abs(diag['matched_step_l2'] / diag['reference_step_l2'] - 1) <= 1e-6
            geometries.append(diag)
        assert len(gains) == len(fit['reference_development_gains'][arm])
        for seen, expected in zip(gains, fit['reference_development_gains'][arm]):
            close(seen, expected)
        assert statistics.mean(gains) >= spec['gates']['reference_dev_minimum']
        assert sum(x > 0 for x in gains) >= spec['gates']['minimum_favorable_seeds']
        results[arm] = {
            'reference_development_gain': statistics.mean(gains),
            'shifted_to_reference_first_update_norm_per_seed': [
                g['treatment_step_l2'] / g['reference_step_l2'] for g in geometries],
            'shifted_to_reference_first_update_cosine_per_seed': [g['treatment_step_cosine'] for g in geometries],
            'matched_first_update_max_relative_norm_error': max(
                abs(g['matched_step_l2'] / g['reference_step_l2'] - 1) for g in geometries),
            'one_development_window_mean_nll_change_per_step': {
                mode: statistics.mean(g[mode]['nll_change'] for g in geometries)
                for mode in ('reference', 'shifted', 'matched_shifted')},
            'one_development_window_mean_forward_kl_per_step': {
                mode: statistics.mean(g[mode]['forward_kl'] for g in geometries)
                for mode in ('reference', 'shifted', 'matched_shifted')},
            'mean_dev_trajectory_nll': {
                mode: {age: statistics.mean(fit['by_seed'][s]['arms'][arm]['modes'][mode]['scores'][age]['nll']
                                            for s in seeds) for age in ages} for mode in MODES},
        }
    return results


def check_held(spec, held):
    assert held['phase'] == 'held' and held['held_books'] == spec['panels']['held']
    assert held['gpu'] == spec['expected_cuda_gpu'] and held['private_rows_exported'] == 0
    absolute = held['absolute']
    seeds = spec['seeds']
    assert set(absolute) == {'untouched'} | {f'{s}-{a}-{m}' for s in seeds
                                            for a in ARCHITECTURES for m in ('frozen', *MODES)}
    assert held['canonical_logged_logit_and_route_parity_all_held'] == dict.fromkeys(ARCHITECTURES, True)
    for row in absolute.values():
        assert set(row) == {'held', 'retention'}
        for role, values in row.items():
            assert values['targets'] == spec['width'] * spec['panels'][role]
            close(values['perplexity'], math.exp(values['nll']))
    recalculated = {}
    for arm in ARCHITECTURES:
        recalculated[arm] = []
        for seed in seeds:
            reference = absolute[f'{seed}-{arm}-reference']
            assert reference['held']['full_vocab_all_positions'] is False
            for mode in CANONICAL:
                assert absolute[f'{seed}-{arm}-{mode}'] == reference
            shifted = absolute[f'{seed}-{arm}-shifted-native']
            recalculated[arm].append(shifted['held']['nll'] - reference['held']['nll'])
    recalculated['architecture_by_gauge'] = [k - d for k, d in zip(recalculated['kam'], recalculated['dot'])]
    for arm, values in recalculated.items():
        contrast = held['contrasts'][arm]
        assert len(values) == len(contrast['delta_per_seed'])
        for estimate, actual in zip(contrast['delta_per_seed'], values):
            close(estimate, actual)
        close(contrast['mean'], statistics.mean(values))
        assert contrast['paired_ci95'][0] <= contrast['mean'] <= contrast['paired_ci95'][1]
    gates = spec['gates']
    signs = gates['minimum_favorable_seeds']
    assert held['fixed_kam_gauge_passed'] is passes(held['contrasts']['kam'], gates['primary_effect_minimum'], signs) is True
    assert held['fixed_architecture_interaction_passed'] is passes(
        held['contrasts']['architecture_by_gauge'], gates['interaction_minimum'], signs) is True
    retry = data(RECEIPTS / 'retry-audit.json')
    assert retry['complete_retry_sha256'] == sha(RECEIPTS / 'held-aggregate.json')
    assert retry['repeat_checkpoint_summary_cells'] == len(absolute) == 31
    assert retry['fixed_gate_fields_are_python_bool'] is True
    assert retry['failed_field'] == 'fixed_architecture_interaction_passed'
    assert retry['private_rows_exported'] == 0 and retry['held_books'] == held['held_books']
    result = {}
    for arm in ARCHITECTURES:
        for mode in ('frozen', *MODES):
            values = [absolute[f'{seed}-{arm}-{mode}'] for seed in seeds]
            result[f'{arm}-{mode}'] = summarize(values)
    result['untouched'] = summarize([absolute['untouched']])
    return result


def summarize(values):
    summary = {}
    for role in ('held', 'retention'):
        nll = statistics.mean(row[role]['nll'] for row in values)
        summary[role] = {'nll': nll, 'perplexity_exp_mean_nll': math.exp(nll),
                         'token_accuracy': statistics.mean(row[role]['accuracy'] for row in values)}
    return summary


def verify():
    stage = check_sources()
    spec = data(stage / 'protocol.json')
    check_source_seals(stage, spec)
    fit = data(RECEIPTS / 'fit-public-projection.json')
    held = data(RECEIPTS / 'held-aggregate.json')
    fit_results = check_fit(stage, spec, fit, held)
    absolute = check_held(spec, held)
    jobs = scheduled(RECEIPTS / 'accounting.txt')
    assert jobs['53734097']['state'] == 'FAILED'
    assert jobs[held['job_id']]['state'] == 'COMPLETED' and jobs[held['job_id']]['exit'] == '0:0'
    assert sum(row['gpu_s'] for row in jobs.values()) == 975
    fits = {seed: row['job_id'] for seed, row in fit['by_seed'].items()}
    display = check_fit_scheduler(fits, jobs)
    return {'held_seed_means': absolute, 'first_step_and_dev': fit_results, 'held_paired_contrasts': held['contrasts'],
            'canonical_held_sampled_logits_and_routes_exact': True, 'held_summaries': len(held['absolute']),
            'sealed_fit_job_ids_by_seed': fits, 'sealed_fit_display_job_ids_by_seed': display,
            'held_job_id': held['job_id'], 'scheduler_receipts': jobs,
            'archival_sources_verified': True, 'private_rows_exported': 0}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--emit-summary', action='store_true', help='print the machine-readable derived aggregate')
    args = cli.parse_args()
    result = verify()
    if args.emit_summary:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    else:
        print('Verified frozen transport sources, 3 paired seeds, 6 origins, 31 held summaries and both registered gates.')

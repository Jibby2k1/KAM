#!/usr/bin/env python3
"""Check the single-node x86 oracle aggregate against the sealed protocol."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
from pathlib import Path
from statistics import median


def savings(native, candidate):
    deltas = [a - b for a, b in zip(native, candidate)]
    center = median(deltas)
    mad = median(abs(value - center) for value in deltas)
    positive = sum(value > 0 for value in deltas)
    return {
        'by_paired_block_us': deltas,
        'median_us': center,
        'paired_saving_MAD_us': mad,
        'positive_blocks': positive,
        'clears_operational_jitter': center > 2 * mad and positive >= 9,
        'fraction_of_native_wall_median': center / median(native),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job')
    parser.add_argument('manifest', type=Path)
    parser.add_argument('receipt_dir', type=Path)
    args = parser.parse_args()
    man = args.manifest.read_bytes()
    lock = json.loads(man)
    result = json.loads((args.receipt_dir / 'summary.json').read_bytes())
    accounting = (args.receipt_dir / 'sacct.txt').read_text().strip().splitlines()
    assert len(accounting) == 1
    job, account, partition, state, code, elapsed, tres, node = accounting[0].split('|')
    resources = dict(field.split('=', 1) for field in tres.split(','))
    assert job == args.job == result['slurm_job_id']
    assert account == lock['allocation']['account'] and partition == lock['allocation']['partition']
    assert state == 'COMPLETED' and code == '0:0' and resources['node'] == '1'
    assert resources['cpu'] == '2' and all('gpu' not in key for key in resources)
    assert result['node'].split('.')[0] == node.split('.')[0]
    assert result['manifest_sha256'] == sha256(man).hexdigest() and result['action'] == 'run'

    cpus = result['cpu_topology']
    assert len(cpus) == 2 and cpus[0]['cpu'] < cpus[1]['cpu']
    assert cpus[0]['socket'] == cpus[1]['socket'] and cpus[0]['core'] != cpus[1]['core']
    assert cpus[0]['numa'] == cpus[1]['numa']
    # Validate every row before interpreting a paired difference.
    row_ids = {(threads, seed) for seed in lock['seeds'] for threads in lock['threads']}
    assert set(result['rows']) == {f'{threads}t-{seed}' for threads,seed in row_ids}
    updates = lock['warmup_updates'] + lock['timed_updates']
    trials = lock['balanced_trials']
    sampler = Counter(list(permutations(lock['arms'])) * 2)
    data = {}
    for threads, seed in sorted(row_ids):
        label = f'{threads}t-{seed}'
        row = result['rows'][label]
        assert row['thread_count'] == row['intraop_thread_count'] == threads and row['seed'] == seed
        assert row['interop_thread_count'] == 1 and row['runtime'] == lock['runtime']
        expected_cpus = {item['cpu'] for item in cpus[:threads]}
        for point in ('affinity_before_import', 'affinity_after_audit', 'affinity_after_timings'):
            evidence = row[point]
            assert expected_cpus == set(evidence['process_cpus'])
            assert expected_cpus == set().union(*(set(thread['cpus']) for thread in evidence['thread_masks']))
        assert row['audit_updates'] == updates and row['stepwise_bitwise_checks_vs_native'] == 2 * updates
        assert row['bitwise_terminal_checks'] == 3 * trials
        assert sum(row['dispatch_counts'].values()) == updates * trials
        assert Counter(map(tuple,row['paired_block_orders'])) == sampler
        for key in ('wall_samples_us','process_cpu_samples_us'):
            assert set(row[key]) == set(lock['arms'])
            for samples in row[key].values():
                assert len(samples) == trials and all(isfinite(x) and x > 0 for x in samples)
        timing = row['wall_samples_us']
        assert row['wall_medians_us'] == {arm: median(values) for arm,values in timing.items()}
        assert row['save_vs_native'] == {arm:savings(timing['native'], timing[arm]) for arm in lock['arms'][1:]}
        assert row['incremental_oracle_vs_guarded'] == savings(timing['guarded'],timing['known_indices'])
        data[label] = {
            'wall_medians_us': row['wall_medians_us'],
            'save_vs_native': {arm:{k:v for k,v in cells.items() if k != 'by_paired_block_us'} for arm,cells in row['save_vs_native'].items()},
            'guarded_dispatch': row['dispatch_counts'],
        }
    flags = {}
    for arm in ('guarded', 'known_indices'):
        rows = [result['rows'][f'2t-{seed}']['save_vs_native'][arm] for seed in lock['seeds']]
        jitter = f'two_thread_{arm}_clears_jitter'
        practical = f'{jitter}_and_practical_floor'
        flags[jitter] = all(row['clears_operational_jitter'] for row in rows)
        flags[practical] = all(row['clears_operational_jitter'] and row['fraction_of_native_wall_median'] >= lock['practical_floor_fraction'] for row in rows)
        assert result[jitter] == flags[jitter] and result[practical] == flags[practical]
    audit = {
        'job': job, 'account': account, 'partition': partition, 'state': state, 'elapsed': elapsed,
        'resource_allocation': resources, 'manifest_sha256': result['manifest_sha256'],
        'summary_sha256':sha256((args.receipt_dir / 'summary.json').read_bytes()).hexdigest(),
        'compiler_version':result['compiler_version'], 'selector_binary_sha256':result['selector_binary_sha256'],
        'node': node, 'cpu_model':result['cpu_model'], 'topology': cpus,
        'stepwise_checks':len(data)*2*updates, 'terminal_checks':len(data)*3*trials,
        'registered_decisions':flags, 'groups':data,
    }
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

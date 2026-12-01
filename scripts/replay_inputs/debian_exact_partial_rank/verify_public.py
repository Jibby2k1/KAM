"""Verify exact stable rank and aggregated corpus CPU timings without source rows."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_timing(cells, minimum_repeats):
    for value in cells.values():
        clocks = value['wall_microseconds']
        for arm, times in clocks.items():
            assert len(times) == minimum_repeats and median(times) == value['median_wall_microseconds'][arm]
        elapsed = [(ref - part)/ref for ref, part in zip(clocks['reference'], clocks['partial'], strict=True)]
        assert median(elapsed) == value['median_paired_fractional_savings']


def main():
    package = Path(__file__).resolve().parent
    repo = package.parents[2]
    for name, expectation in read(package / 'manifest.json').items():
        assert digest(repo / name) == expectation
    generated_lock = package / 'lock.json'
    actual_lock = package / 'real-lock.json'
    for name, filename in (('dense_scout.py','debian_gtr_dense_scout/dense_scout.py'),
                           ('scout-source.py','debian_development_lexical_scout/scout-source.py')):
        assert digest(package.parent / filename) == read(actual_lock)['files'][name]
    out_dir = repo / 'results/general_benchmarks_evidence_loss'
    generated = read(out_dir / 'ld-exact-partial-corpus-rank-generated.json')
    assert generated['source_lock_sha256'] == digest(generated_lock)
    assert generated['source_is_generated_only'] and generated['timing_gate']
    assert generated['test_rank_rows'] == 1494 and generated['unstable_naive_reference_mismatches'] == 373
    assert generated['partial_order_mismatches'] == 0
    for row in generated['timings'].values():
        verify_timing(row, 12)
    x86_path = out_dir / 'ld-exact-partial-corpus-rank-x86.json'
    x86, schedule = read(x86_path), read(package / 'x86-schedule.json')
    assert digest(x86_path) == schedule['remote_result_sha256']
    assert schedule['job_id'] == 53676600 and schedule['state'] == 'COMPLETED'
    assert schedule['allocated_cpus'] == schedule['affinity_count'] == 1 and schedule['gpu_devices'] == 0
    assert x86['source_lock_sha256'] == digest(generated_lock)
    assert x86['source_is_generated_only'] and x86['test_rank_rows'] == 1494
    assert x86['partial_order_mismatches'] == 0 and x86['unstable_naive_reference_mismatches'] == 282
    assert set(x86['timings']) == {'37197', '100000'}
    for row in x86['timings'].values():
        verify_timing(row, 12)
        for name, minimum in (('dense_select', .15), ('fused_select', .15), ('fused_complete', .03)):
            assert row[name]['median_paired_fractional_savings'] >= minimum
    assert x86['timing_gate']
    actual = read(out_dir / 'ld-exact-partial-corpus-rank-debian.json')
    assert actual['source_lock_sha256'] == digest(actual_lock)
    assert actual['actual_blind_input_data_used'] and not actual['model_fit_or_labels_read']
    assert actual['fidelity_gate_passed'] and actual['post_encoding_full_ranking_timing_gate_passed']
    assert sum(row['comparisons'] for row in actual['parity'].values()) == 652
    assert all(row['ordered_row_mismatches'] == {'dense':0,'hybrid':0} for row in actual['parity'].values())
    for row in actual['latency'].values():
        verify_timing(row, 8)
        assert row['hybrid_post_query_encoding']['median_paired_fractional_savings'] >= .03
    print('Verified generated tie checks, exact ordered results and paired ranking-stage timing.')


if __name__ == '__main__':
    main()

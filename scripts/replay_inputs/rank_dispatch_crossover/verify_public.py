"""Verify the generated exact rank crossover and the two all-tie guard decisions."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import geometric_mean


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    repo = root.parents[2]
    for path, pin in read(root/'manifest.json').items():
        assert digest(repo/path) == pin
    locked_helper = digest(root.parent/'debian_exact_partial_rank/run.py')
    for name in ('crossover','guard_initial','guard_confirmed'):
        scope = root/name
        locked = read(scope/'lock.json')
        assert locked['runner_sha256'] == digest(scope/'run.py')
        assert locked['protocol_sha256'] == digest(scope/'protocol.json')
        assert locked.get('helper_sha256',locked.get('module_sha256')) == locked_helper
    result = repo/'results/general_benchmarks_evidence_loss'
    crossover = read(result/'ld-stable-rank-dispatch-crossover.json')
    assert crossover['no_model_or_source_data'] and crossover['heldout']['matched_scores']==2292
    assert crossover['fit_selection_sha256'] == digest(root/'crossover/calibration.json')
    assert crossover['input_lock_sha256'] == digest(root/'crossover/lock.json')
    policy = crossover['heldout']['selected_policy']
    assert policy['min_count']==512 and policy['max_selected_fraction']==.5
    main_rows=[row for row in crossover['rows'] if row['distribution']!='all_equal']
    assert crossover['heldout']['geo_dispatch_vs_full'] == geometric_mean(row['dispatch_over_full'] for row in main_rows)
    assert crossover['heldout']['acceptance'] and crossover['heldout']['geo_dispatch_vs_full'] <= .9
    assert crossover['heldout']['worst_stress_dispatch_vs_full'] > 3.7
    initial=read(root/'guard_initial/aggregate.json')
    guarded=read(result/'ld-stable-rank-all-tie-guard.json')
    for item in (initial,guarded):
        assert item['exact_rank_checks']==1026 and item['scope_generated_only']
        eq = [r['median_batch_us'] for r in item['observations'] if r['distribution']=='equal']
        assert item['new_equal_worst_vs_full'] == max(r['guarded']/r['full'] for r in eq)
        assert item['new_equal_geomean_vs_full'] == geometric_mean(r['guarded']/r['full'] for r in eq)
    assert not initial['passes'] and initial['new_equal_worst_vs_full'] > 1.1
    assert guarded['passes'] and guarded['new_equal_worst_vs_full'] <= 1.1
    assert guarded['typical_guarded_vs_previous_partial'] <= 1.05
    print('Verified rank crossover, the rejected all-tie guard, and the independently seeded repair.')


if __name__ == '__main__':
    main()

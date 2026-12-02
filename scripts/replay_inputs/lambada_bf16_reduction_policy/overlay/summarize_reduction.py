"""Verify and summarize E198 aggregate-only isolated CUDA projection receipts."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import median

from common import HERE, checked, digest, key, plan, require, write
from compact import RESTRICTED
from diagnose import APPLICATION_LIMIT, ASSIGNMENTS, DEVICE_LIMIT
from projection import LAYOUTS, OPS, PAIRS, TIMING_REPS, TIMING_ROUNDS
from reduction import WIDTH
from run_projection import SEEDS
from run_reduction import HISTORICAL_PIN, STUDY
from summarize_projection import combine, verify_pair

FLAGS = ('true', 'false')
CONTROL = tuple(pair for pair in PAIRS if pair not in WIDTH)


def decisions(counts, repeats, n):
    def exact(op, flag, pair):
        return counts[op][flag][pair]['raw_exact_cases'] == n
    reproduced = (all(counts[op]['true'][pair]['raw_exact_cases'] == 0 for op in ('k_proj','v_proj') for pair in WIDTH)
                  and all(exact('q_proj', 'true', p) for p in WIDTH)
                  and all(exact(op, 'true', p) for op in OPS for p in CONTROL)
                  and all(repeats[op]['true'] for op in OPS))
    return {'e192_true_baseline_reproduced': reproduced,
            'primary_k_width_bit_parity_restored': reproduced and exact('k_proj', 'false', WIDTH[0]),
            'all_projection_cross_width_parity_restored': reproduced and
              all(exact(op, 'false', p) for op in OPS for p in PAIRS) and all(repeats[op]['false'] for op in OPS)}


def verify_timing(profile):
    require(set(profile) == {'bf16_paired_by_layout', 'fp32_precast_by_layout'}, 'unregistered projection timing arm')
    paired = profile['bf16_paired_by_layout']
    require(set(paired) == set(profile['fp32_precast_by_layout']) == set(LAYOUTS), 'timing layout set differs')
    for value in paired.values():
        ts = value['per_round_microseconds']
        require(set(ts) == set(FLAGS) and all(len(v) == TIMING_ROUNDS and all(isfinite(t) and t > 0 for t in v)
                    for v in ts.values()) and value['calls_per_interval'] == TIMING_REPS
                and value['event_intervals'] == TIMING_ROUNDS, 'CUDA event interval schedule differs')
        ratios = [off/on for off, on in zip(ts['false'], ts['true'], strict=True)]
        require(ratios == value['per_round_false_over_true'] and median(ratios) == value['false_over_true_median']
                and min(ratios) == value['false_over_true_min'] and max(ratios) == value['false_over_true_max'],
                'invalid per-round paired CUDA timing math')


def summarize(root, pin):
    terminal = checked(root/'terminal.json', pin)
    past = checked(HERE/'e192-historical-generated-summary.json', HISTORICAL_PIN)
    runtime = terminal['runtime']
    require(terminal['study'] == STUDY and terminal['status'] == 'generated-only-complete'
            and terminal['native_wire_opened'] is False and terminal['contains_per_coordinate_tensors'] is False
            and terminal['seeds'] == list(SEEDS) and terminal['views'] == list(RESTRICTED)
            and terminal['historical_e192_summary_sha256'] == HISTORICAL_PIN
            and terminal['protocol_sha256'] == digest(HERE/'PROTOCOL_E198.md')
            and terminal['cpu_fixture_sha256'] == digest(HERE/'reduction-cpu-fixture.json')
            and 0 < terminal['elapsed_s'] < APPLICATION_LIMIT
            and all(runtime[k] == v for k,v in plan()['runtime'].items()), 'incomplete source or runtime attestation')
    precision = terminal['backend_precision']
    initial = precision['initial_allow_bf16_reduced_precision_reduction']
    require(precision['allow_tf32'] is False and precision['fp32_matmul_precision'] == 'highest' and type(initial) is bool
            and initial is precision['ending_allow_bf16_reduced_precision_reduction'], 'runtime precision or flag contamination')
    artifacts = terminal['aggregate_artifact_sha256s']
    require(set(artifacts) == {key(assignment) for assignment in ASSIGNMENTS}, 'wrong checkpoint assignment roster')
    cases, device_peaks, projection_timing = [], {}, {}
    for assignment in ASSIGNMENTS:
        name = key(assignment)
        doc = checked(root/f'flag-{name}.json', artifacts[name])
        require(doc['assignment'] == list(assignment) and max(doc['device_peak'].values()) <= DEVICE_LIMIT
                and set(doc['by_seed']) == {str(seed) for seed in SEEDS}, 'checkpoint, seed or device limit changed')
        device_peaks[name] = doc['device_peak']
        for seed in SEEDS:
            views = doc['by_seed'][str(seed)]
            require(set(views) == set(RESTRICTED), 'missing generated view')
            for mode, case in views.items():
                require(case['aligned_visible_input_raw_exact'] and case['native_compact_norm']['changed_raw_bits'] == 0
                        and case['flag_getters'] == {'true': True, 'false': False} and case['entry_and_exit_flags_equal']
                        and set(case['operators']) == set(OPS) and set(case['layouts']) == set(LAYOUTS),
                        'incomplete generated alignment, flag or projection evidence')
                for layout, dims in case['layouts'].items():
                    width = 40 if layout.startswith('compact40') else 64
                    require(dims['shape'][:2] == [4,width] and dims['visible_rows']+dims['blocked_rows'] == 4*width,
                            'carrier dimensions differ from frozen geometry')
                timed_case = assignment == ASSIGNMENTS[0] and seed == SEEDS[0]
                operators = case['operators']
                require((case['cuda_timing_pack_only'] is not None) == timed_case and
                        all((v['cuda_timing_projection_only'] is not None) == timed_case for v in operators.values()),
                        'unexpected projection timing outside the registered schedule')
                if timed_case:
                    require(set(case['cuda_timing_pack_only']) == set(LAYOUTS)-{'native64','compact40_actual'},
                            'pack-only scope differs')
                    timed_ops = {op:v['cuda_timing_projection_only'] for op,v in operators.items()}
                    for value in timed_ops.values():
                        verify_timing(value)
                    projection_timing[mode] = {'pack_only': case['cuda_timing_pack_only'], 'projection_only': timed_ops}
                cases.append(operators)
    n = len(cases)
    require(n == 27, 'incomplete generated treatment roster')

    def group(items, expected_keys, dtype):
        require(all(set(x) == set(expected_keys) for x in items), 'unknown projection contrast')
        for row in items:
            for value in row.values():
                verify_pair(value, dtype)
        return {label: combine([x[label] for x in items]) for label in expected_keys}

    by_flag, cross_flag, fp32, reference, repeats, delta, repairs = {}, {}, {}, {}, {}, {}, {}
    for op in OPS:
        selected = [r[op] for r in cases]
        require(all(set(x['by_bf16_flag']) == set(x['vs_rounded_fp32_bf16']) == set(FLAGS) for x in selected),
                'incomplete Boolean measurement arms')
        by_flag[op] = {f: group([z['by_bf16_flag'][f]['comparisons'] for z in selected], PAIRS, 'torch.bfloat16') for f in FLAGS}
        cross_flag[op] = group([z['same_layout_cross_flag'] for z in selected], LAYOUTS, 'torch.bfloat16')
        fp32[op] = {f: group([x[f] for x in selected], PAIRS, dtype) for f, dtype in
                    [('fp32_before_round','torch.float32'), ('fp32_rounded_bf16','torch.bfloat16')]}
        reference[op] = {f: group([x['vs_rounded_fp32_bf16'][f] for x in selected], LAYOUTS, 'torch.bfloat16') for f in FLAGS}
        repeats[op] = {}
        for f in FLAGS+('fp32',):
            entries = [z['fp32_same_layout_repeat_raw_exact'] if f == 'fp32' else
                       z['by_bf16_flag'][f]['same_layout_repeat_raw_exact'] for z in selected]
            require(all(set(x) == set(LAYOUTS) and all(type(check) is bool for check in x.values()) for x in entries),
                    'projection same-layout repeat roster differs')
            repeats[op][f] = sum(sum(x.values()) for x in entries)
        prior = past['matched_counts_by_projection'][op]['stock_bf16']
        delta[op] = {p: by_flag[op]['true'][p]['changed_raw_bits']-prior[p]['changed_raw_bits'] for p in PAIRS}
        repairs[op] = {}
        for p in PAIRS:
            matches = [(x['by_bf16_flag']['true']['comparisons'][p]['changed_raw_bits'] == 0,
                        x['by_bf16_flag']['false']['comparisons'][p]['changed_raw_bits'] == 0) for x in selected]
            repairs[op][p] = {'true_only_exact': matches.count((True,False)), 'false_only_exact': matches.count((False,True)),
                              'both_exact': matches.count((True,True)), 'neither_exact': matches.count((False,False))}
    repeat_pass = {op: {f: k == n*len(LAYOUTS) for f,k in row.items()} for op,row in repeats.items()}
    return {'study': STUDY, 'verified_terminal_sha256': pin, 'logical_cases': n, 'runtime': runtime, 'backend_precision': precision,
            'device_peak_by_assignment': device_peaks, 'matched_counts': by_flag, 'same_layout_flag_comparison': cross_flag,
            'paired_parity_by_operator_and_contrast': repairs, 'true_raw_bit_count_change_from_e192': delta,
            'fp32_controls': fp32, 'same_layout_bf16_vs_rounded_fp32': reference, 'same_layout_repeat_counts': repeats,
            'registered_decisions': decisions(by_flag, repeat_pass, n),
            'untouched_seed_188123_event_timings': projection_timing,
            'native_wire_opened': False, 'end_to_end_performance_claim': False}


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--terminal-sha', required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    print(write(a.output, summarize(a.run, a.terminal_sha), sync=True))

"""Offline verification of E202 aggregate fidelity, allowed timing and fixed contrasts."""
from argparse import ArgumentParser
from collections import Counter
from math import fsum, isfinite
from pathlib import Path
from statistics import median

from common import HERE, checked, digest, key, plan, require, write
from compact import RESTRICTED
from compaction_flag import ARMS, COMPARISONS, TAPS, TIMING_ROUNDS, decisions
from diagnose import APPLICATION_LIMIT, ASSIGNMENTS, DEVICE_LIMIT, WORD_NLL_GATE
from run_compaction_flag import E198_PIN, STUDY
from run_projection import SEEDS
from summarize_projection import combine, verify_pair


def verify_case(case, renumber):
    require(case['physical_shape']==[4,64] and case['compact_shape']==[4,40]
            and case['support_gold_and_positions_exact'] and case['words']==4 and case['target_tokens']==10
            and 0<case['aligned_retained_rows']<=160 and set(case['actual_mask_position_checks'])==set(ARMS)
            and set(case['same_arm_repeats_raw_exact'])==set(ARMS)
            and set(case['masked_mutation_exact'])=={'physical_true','physical_false'}
            and set(case['renumbered_rope_changes_logits'])==({'compact_true','compact_false'} if renumber else set())
            and set(case['comparisons'])==set(COMPARISONS),'missing actual geometry or generated treatment')
    require(len(set(case['actual_mask_position_checks'].values()))==1 and min(case['actual_mask_position_checks'].values())>1,
            'missing all-layer empirical hook count')
    for name in ('same_arm_repeats_raw_exact','masked_mutation_exact','renumbered_rope_changes_logits'):
        require(all(type(v)is bool for v in case[name].values()),'malformed fidelity control bit')
    for x in case['comparisons'].values():
        logits=x['target_vocabulary_logits']
        verify_pair(logits,'torch.bfloat16')
        require(x['n_targets']==logits['compared_rows']==10 and x['n_words']==4 and
                set(x['early_projection_taps'])==set(TAPS) and
                0<=x['argmax_disagreements']<=10 and 0<=x['word_correctness_disagreements']<=4 and
                isfinite(x['max_abs_word_nll_change']) and 0<=x['max_abs_word_nll_change'] and
                abs(x['mean_word_nll_change'])<=x['max_abs_word_nll_change'] and
                x['practical_gate_pass']==(x['max_abs_word_nll_change']<=WORD_NLL_GATE and x['argmax_disagreements']==0) and
                x['raw_bitwise_target_parity']==(logits['changed_raw_bits']==0),'malformed score or registered gate')
        for t in x['early_projection_taps'].values():
            verify_pair(t,'torch.bfloat16')
            require(t['compared_rows']==case['aligned_retained_rows'],'unaligned early projection diagnostic')
        first=next((n for n in TAPS if x['early_projection_taps'][n]['changed_raw_bits']),None)
        expected=first or ('target_logits' if logits['changed_raw_bits'] else None)
        require(x['first_different_measured_site']==expected,'first traced change differs from diagnostics')


def verify_timing(case):
    samples=case['per_round_ms']
    require(set(samples)==set(ARMS) and set(case['median_ms'])==set(ARMS) and
            set(case['same_round_ratio_compared_to_reference'])==set(case['median_ratio'])==set(COMPARISONS),
            'timing arms or contrasts changed')
    for key,times in samples.items():
        require(len(times)==TIMING_ROUNDS and all(isfinite(v) and v>0 for v in times)
                and case['median_ms'][key]==median(times),'invalid wall-clock samples')
    for key,(a,b) in COMPARISONS.items():
        ratios=[y/x for x,y in zip(samples[a],samples[b],strict=True)]
        require(ratios==case['same_round_ratio_compared_to_reference'][key] and median(ratios)==case['median_ratio'][key],
                'invalid same-round matched timing ratio')


def summarize(root, pin):
    terminal=checked(root/'terminal.json',pin)
    expected_runtime=plan()['runtime']
    require(terminal['study']==STUDY and terminal['generated_only'] and not terminal['untouched_native_source_opened']
            and not terminal['native_input_interface'] and terminal['source_e198_summary_sha256']==E198_PIN
            and terminal['protocol_sha256']==digest(HERE/'PROTOCOL_E202.md')
            and terminal['cpu_fixture_sha256']==digest(HERE/'compaction-flag-cpu-fixture.json')
            and terminal['generated_seeds']==list(SEEDS) and terminal['generated_restricted_views']==list(RESTRICTED)
            and 0<terminal['elapsed_s']<APPLICATION_LIMIT and not terminal['allow_tf32']
            and terminal['initial_and_final_allow_bf16_reduced_precision_reduction'] is True
            and all(terminal['runtime'][k]==v for k,v in expected_runtime.items()), 'unrecognized runtime or source scope')
    gate_pin=terminal['fidelity_gate_sha256']
    gate=checked(root/'fidelity-gate.json',gate_pin)
    require(set(gate['fidelity_file_hashes'])=={key(x) for x in ASSIGNMENTS} and gate['completed_cases']==27,
            'incomplete fidelity assignment denominator')
    all_cases=[]
    for assign in ASSIGNMENTS:
        tag=key(assign)
        doc=checked(root/f'fidelity-{tag}.json',gate['fidelity_file_hashes'][tag])
        require(doc['assignment']==list(assign) and max(doc['device_peak'].values())<=DEVICE_LIMIT and
                set(doc['by_seed'])=={str(s) for s in SEEDS}, 'fidelity axes or memory unexpectedly changed')
        for seed in SEEDS:
            views=doc['by_seed'][str(seed)]
            require(set(views)==set(RESTRICTED),'missing fidelity view')
            for mode,case in views.items():
                verify_case(case,seed==SEEDS[0] and mode=='keep_a')
                all_cases.append(case)
    registered=decisions(all_cases)
    require(registered==gate['decision'],'aggregate registered gate differs from case data')
    comparison={}
    for name in COMPARISONS:
        cells=[c['comparisons'][name] for c in all_cases]
        comparison[name]={
            'cases':len(cells),'target_tokens':sum(x['n_targets'] for x in cells),'words':sum(x['n_words'] for x in cells),
            'all_logits':combine([x['target_vocabulary_logits'] for x in cells]),
            'early_projection_taps':{tap:combine([x['early_projection_taps'][tap] for x in cells]) for tap in TAPS},
            'first_changed_measured_site_cases':dict(Counter(x['first_different_measured_site'] or 'all_exact' for x in cells)),
            'argmax_disagreements':sum(x['argmax_disagreements'] for x in cells),
            'word_correctness_disagreements':sum(x['word_correctness_disagreements'] for x in cells),
            'maximum_abs_word_nll_change':max(x['max_abs_word_nll_change'] for x in cells),
            'maximum_abs_token_nll_change':max(x['max_abs_token_nll_change'] for x in cells),
            'mean_word_nll_change':fsum(x['mean_word_nll_change']*x['n_words'] for x in cells)/sum(x['n_words'] for x in cells),
            'max_reference_top2_margin_at_greedy_change':max((x['before_top2_margin']['maximum_margin_at_argmax_change']
                       for x in cells if x['argmax_disagreements']),default=None),
        }
    timing=None
    paths=terminal['timing_file_hashes']
    if registered['timing_admitted']:
        require(terminal['status']=='generated-complete-timed' and set(paths)=={key(x) for x in ASSIGNMENTS},
                'complete timing suite absent after registered fidelity pass')
        timed=[]
        for assign in ASSIGNMENTS:
            tag=key(assign)
            doc=checked(root/f'timing-{tag}.json',paths[tag])
            require(doc['assignment']==list(assign) and doc['fidelity_gate_sha256']==gate_pin
                    and max(doc['device_peak'].values())<=DEVICE_LIMIT and set(doc['by_seed'])=={str(s) for s in SEEDS},
                    'timing assignment, resource or gate pin changed')
            for views in doc['by_seed'].values():
                require(set(views)==set(RESTRICTED),'missing matched timing view')
                for case in views.values():
                    verify_timing(case)
                    timed.append(case)
        require(len(timed)==27,'timing denominator incomplete')
        timing={'fixed_generated_cases':len(timed), 'rounds_per_case':TIMING_ROUNDS,
                'median_case_wall_ms_by_arm':{a:median(x['median_ms'][a] for x in timed) for a in ARMS},
                'median_case_paired_runtime_ratio':{n:median(x['median_ratio'][n] for x in timed) for n in COMPARISONS}}
    else:
        require(terminal['status']=='generated-complete-timing-withheld' and not paths and not list(root.glob('timing-*.json')),
                'timing recorded despite failed fidelity gate')
    return {'study':STUDY,'verified_terminal_sha256':pin,'registered_fidelity_gate_sha256':gate_pin,'runtime':terminal['runtime'],
            'registered_fidelity_decisions':registered,'generated_fidelity_by_contrast':comparison,
            'actual_mask_position_checks':sum(sum(c['actual_mask_position_checks'].values()) for c in all_cases),
            'same_arm_exact_repeat_control_counts':{n:sum(c['same_arm_repeats_raw_exact'][n] for c in all_cases) for n in ARMS},
            'masked_mutation_exact_control_counts':{n:sum(c['masked_mutation_exact'][n] for c in all_cases)
                                                 for n in ('physical_true','physical_false')},
            'renumbered_rope_sensitive_controls':{n:sum(c['renumbered_rope_changes_logits'].get(n,False) for c in all_cases)
                                                for n in ('compact_true','compact_false')},
            'generated_timing_if_admitted':timing,'native_inputs_opened':False,'native_speed_claim':False}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--terminal-sha',required=True)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    print(write(a.output,summarize(a.run,a.terminal_sha),sync=True))

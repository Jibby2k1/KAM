"""Generated tiny CPU geometry, scope and fidelity/timing admission canary."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import median

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import write
from compact import RESTRICTED
from compaction_flag import ARMS, COMPARISONS, decisions, run_case, timed_order
from distal_geometry import Decoder
from generated_fixture import TinyCpuStack
from geometry import Decoder as CompactDecoder
from probe import full_fixture_rows
from reduction import flag_get
from run_projection import SEEDS
from summarize_compaction_flag import verify_case, verify_timing


def fixture(out):
    torch.set_num_threads(1)
    torch.manual_seed(548167)
    prior=flag_get(torch)
    cfg=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                    num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    cfg._attn_implementation='sdpa'
    model=LlamaForCausalLM(cfg).eval().bfloat16()
    precision=lambda: torch.autocast('cpu',dtype=torch.bfloat16)
    cases=[]
    for arm in ('pretrained','kam','dot'):
        stack=TinyCpuStack(model,arm)
        stack.modules.bfloat16()
        masked=Decoder(torch,model,stack,precision)
        compact=CompactDecoder(torch,model,stack,precision)
        try:
            for seed in SEEDS:
                for mode in RESTRICTED:
                    case=run_case(torch,masked,compact,full_fixture_rows(seed),mode,0,'cpu',
                                  renumber_check=(seed==SEEDS[0] and mode=='keep_a'))
                    verify_case(case,seed==SEEDS[0] and mode=='keep_a')
                    assert set(case['actual_mask_position_checks'])==set(ARMS)
                    assert all(n==cfg.num_hidden_layers+1 for n in case['actual_mask_position_checks'].values())
                    assert set(case['comparisons'])==set(COMPARISONS)
                    assert all(case['comparisons'][n]['raw_bitwise_target_parity'] for n in
                               ('physical_flag_effect','compact_flag_effect'))
                    cases.append(case)
        finally:
            stack.close()
    assert flag_get(torch) is prior
    qualified=decisions(cases)
    assert qualified['matched_support_control_and_repeat_gate'] and qualified['timing_admitted']
    falsified=deepcopy(cases)
    falsified[0]['comparisons']['deployment_vs_stock_physical']['practical_gate_pass']=False
    assert not decisions(falsified)['timing_admitted']
    falsified=deepcopy(cases)
    falsified[0]['same_arm_repeats_raw_exact']['physical_true']=False
    assert not decisions(falsified)['timing_admitted']
    for offset in range(27):
        order=timed_order(offset)
        assert len(order)==8 and all(len(p)==4 and set(p)==set(ARMS) for p in order)
        assert all(Counter(p[j] for p in order)=={arm:2 for arm in ARMS} for j in range(4))
        pairs=Counter((a,b) for p in order for a,b in zip(p,p[1:]))
        assert len(pairs)==12 and set(pairs.values())=={2}
    wall={arm:[float(i+j+1) for j in range(8)] for i,arm in enumerate(ARMS)}
    ratios={k:[v/u for u,v in zip(wall[a],wall[b],strict=True)] for k,(a,b) in COMPARISONS.items()}
    sample={'per_round_ms':wall,'same_round_ratio_compared_to_reference':ratios,
            'median_ms':{a:median(v) for a,v in wall.items()},'median_ratio':{k:median(v) for k,v in ratios.items()}}
    verify_timing(sample)
    sample['median_ratio']['stock_compaction']+=1.0
    stopped=False
    try:
        verify_timing(sample)
    except ValueError:
        stopped=True
    assert stopped
    print(write(out,{'passed':True,'fixture_backend':'generated CPU','torch_version':torch.__version__,
                     'cases':len(cases),'actual_mask_position_checks':sum(sum(c['actual_mask_position_checks'].values()) for c in cases),
                     'raw_repeat_checks':sum(len(c['same_arm_repeats_raw_exact']) for c in cases),
                     'masked_carrier_mutations':sum(len(c['masked_mutation_exact']) for c in cases),
                     'renumbered_negative_controls':sum(len(c['renumbered_rope_changes_logits']) for c in cases),
                     'comparison_bundles':sum(len(c['comparisons']) for c in cases),'cpu_fidelity_gate':qualified,
                     'negative_admission_controls':2,'balanced_timing_orders_checked_without_timing':27,
                     'offline_case_verifier_successes':27,'synthetic_timing_verifier_positive_and_negative_pass':True,
                     'no_native_input_or_model_file_used':True},sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    fixture(p.parse_args().output)

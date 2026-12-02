"""Generated tiny Llama replay including normal and exceptional flag restoration."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import write
from compact import RESTRICTED
from distal_geometry import Decoder
from generated_fixture import TinyCpuStack
from geometry import Decoder as CompactDecoder
from probe import full_fixture_rows
from projection import LAYOUTS, OPS, PAIRS
from reduction import FLAGS, flag_get, reduction_flag, run_case
from run_projection import SEEDS


def run(path):
    torch.set_num_threads(1)
    torch.manual_seed(548167)
    prior = flag_get(torch)
    class IntentionalFixtureException(Exception):
        pass
    try:
        with reduction_flag(torch, not prior):
            assert flag_get(torch) is not prior
            raise IntentionalFixtureException
    except IntentionalFixtureException:
        assert flag_get(torch) is prior
    with reduction_flag(torch, not prior):
        with reduction_flag(torch, prior):
            assert flag_get(torch) is prior
        assert flag_get(torch) is not prior
    assert flag_get(torch) is prior

    config = LlamaConfig(vocab_size=160, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, pad_token_id=0)
    config._attn_implementation = 'sdpa'
    model = LlamaForCausalLM(config).eval().bfloat16()
    precision = lambda: torch.autocast('cpu', dtype=torch.bfloat16)
    counts = Counter()
    for arm in ('pretrained', 'kam', 'dot'):
        stack = TinyCpuStack(model, arm)
        stack.modules.bfloat16()
        masked = Decoder(torch, model, stack, precision)
        compact = CompactDecoder(torch, model, stack, precision)
        try:
            for seed in SEEDS:
                rows = full_fixture_rows(seed)
                for mode in RESTRICTED:
                    case = run_case(torch, masked, compact, rows, mode, 0, 'cpu', timing=False)
                    assert case['aligned_visible_input_raw_exact'] and case['flag_getters'] == {'false': False, 'true': True}
                    assert case['entry_and_exit_flags_equal'] and case['cuda_timing_pack_only'] is None
                    assert set(case['layouts']) == set(LAYOUTS) and set(case['operators']) == set(OPS)
                    counts['cases'] += 1
                    for bundle in case['operators'].values():
                        assert bundle['cuda_timing_projection_only'] is None
                        assert all(v['changed_raw_bits'] == 0 for v in bundle['same_layout_cross_flag'].values())
                        for label in ('true', 'false'):
                            flagged = bundle['by_bf16_flag'][label]
                            assert set(flagged['comparisons']) == set(PAIRS)
                            assert all(flagged['same_layout_repeat_raw_exact'].values())
                            counts['registered_pair_metric_bundles'] += len(PAIRS)
                            counts['exact_same_layout_repeat_checks'] += len(LAYOUTS)
                        counts['equal_cpu_cross_flag_layout_checks'] += len(LAYOUTS)
        finally:
            stack.close()
    assert flag_get(torch) is prior and len(FLAGS) == 2
    print(write(path, {'passed': True, 'generated_only': True, 'native_wire_opened': False,
                       'boolean_setter_and_getter_worked': True, 'exception_and_nested_scope_restoration': True,
                       'torch_version_cpu_fixture': torch.__version__, 'initial_and_final_flag': prior,
                       'projection_fixture_counts': dict(counts), 'cuda_effect_inferred_from_cpu': False}, sync=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)

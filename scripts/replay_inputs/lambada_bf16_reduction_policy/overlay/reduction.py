"""Generated-only paired restriction of the CUDA BF16 BLAS reduction flag."""
from contextlib import contextmanager
from statistics import median

from common import require
from diagnose import same_raw
from projection import (LAYOUTS, OPS, TIMING_REPS, TIMING_ROUNDS, compare, matrices,
                        output_record, selected, stats, timed)

FLAGS = (True, False)
WIDTH = ('width_only_same_flat_visible_index', 'native_vs_actual_compact')


def flag_name(allowed):
    return 'true' if allowed else 'false'


def flag_get(torch):
    value = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    require(type(value) is bool, 'expected Boolean CUDA BF16 BLAS flag getter')
    return value


@contextmanager
def reduction_flag(torch, allowed):
    require(type(allowed) is bool, 'expected Boolean CUDA BF16 BLAS flag intervention')
    state = torch.backends.cuda.matmul
    prior = flag_get(torch)
    try:
        state.allow_bf16_reduced_precision_reduction = allowed
        require(flag_get(torch) is allowed, 'CUDA BF16 BLAS flag getter disagrees with the requested mode')
        yield
    finally:
        state.allow_bf16_reduced_precision_reduction = prior
        require(flag_get(torch) is prior, 'CUDA BF16 BLAS flag did not restore the prior mode')


@contextmanager
def runtime_precision(torch, autocast, allowed):
    with reduction_flag(torch, allowed), autocast():
        yield


def paired_timing(torch, operations, precision):
    names = tuple(operations)
    intervals = {flag_name(flag): {name: [] for name in names} for flag in FLAGS}
    with torch.inference_mode():
        for flag in FLAGS:
            with runtime_precision(torch, precision, flag):
                for fn in operations.values():
                    for _ in range(3):
                        fn()
                torch.cuda.synchronize()
        for iteration in range(TIMING_ROUNDS):
            offset = iteration % len(names)
            order = names[offset:] + names[:offset]
            for flag in (FLAGS if iteration % 2 == 0 else FLAGS[::-1]):
                events = {}
                with runtime_precision(torch, precision, flag):
                    for name in order:
                        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        start.record()
                        for _ in range(TIMING_REPS):
                            operations[name]()
                        end.record()
                        events[name] = (start, end)
                    torch.cuda.synchronize()
                for name, (start, end) in events.items():
                    intervals[flag_name(flag)][name].append(1000 * start.elapsed_time(end) / TIMING_REPS)
    output = {}
    for name in names:
        paired = {flag: layout[name] for flag, layout in intervals.items()}
        require(all(t > 0 for values in paired.values() for t in values), 'invalid CUDA event duration')
        ratios = [off/on for off, on in zip(paired['false'], paired['true'], strict=True)]
        output[name] = {
            'per_round_false_over_true': ratios, 'per_round_microseconds': paired,
            'false_over_true_median': median(ratios), 'false_over_true_min': min(ratios), 'false_over_true_max': max(ratios),
            'median_us': {key: median(v) for key, v in paired.items()},
            'min_us': {key: min(v) for key, v in paired.items()}, 'max_us': {key: max(v) for key, v in paired.items()},
            'calls_per_interval': TIMING_REPS, 'event_intervals': TIMING_ROUNDS,
        }
    return output


def run_case(torch, masked, compact, rows, mode, pad, device, timing):
    initial_flag = flag_get(torch)
    layouts, input_norm, _, pack = matrices(torch, masked, compact, rows, mode, pad, device, False)
    reference = selected(*layouts['native64'])
    require(all(same_raw(torch, selected(*items), reference) for items in layouts.values()),
            'aligned original normalized visible input changed at projection boundary')
    require(all(x.dtype == torch.bfloat16 for x, _ in layouts.values()), 'prepared inputs must be native BF16')
    layer = masked.model.model.layers[0].self_attn
    disabled = lambda: torch.autocast(device_type=device, enabled=False)
    with torch.inference_mode(), disabled():
        precast = {name: (x.float(), sites) for name, (x, sites) in layouts.items()}
    results = {}
    seen_flags = {}
    for op_name in OPS:
        op = getattr(layer, op_name)
        require(op.weight.dtype == torch.bfloat16, 'registered layer-0 weight is not BF16')
        pointer = op.weight.data_ptr()
        output, reports = {}, {}
        for flag in FLAGS:
            label = flag_name(flag)
            def run_precision():
                return runtime_precision(torch, masked.precision, flag)
            with reduction_flag(torch, flag):
                seen_flags[label] = flag_get(torch)
            result, repeat, dtype = output_record(torch, op, layouts, run_precision)
            require(set(dtype.values()) == {'torch.bfloat16'} and op.weight.data_ptr() == pointer,
                    'projection output dtype or frozen weight identity changed')
            output[label] = result
            reports[label] = {'comparisons': stats(torch, result), 'same_layout_repeat_raw_exact': repeat}
        with torch.inference_mode(), disabled():
            weights = op.weight.detach().float()
            bias = op.bias.detach().float() if op.bias is not None else None
        def fp32(x):
            return torch.nn.functional.linear(x, weights, bias)
        full, fp32_repeats, fp32_dtype = output_record(torch, fp32, precast, disabled)
        require(set(fp32_dtype.values()) == {'torch.float32'}, 'FP32 comparator dtype changed')
        with torch.inference_mode(), disabled():
            rounded = {name: z.to(torch.bfloat16) for name, z in full.items()}
        compare_flags = {name: compare(torch, output['true'][name], output['false'][name]) for name in LAYOUTS}
        vs_reference = {label: {name: compare(torch, values[name], rounded[name]) for name in LAYOUTS}
                        for label, values in output.items()}
        profile = None
        if timing:
            profile = {'bf16_paired_by_layout': paired_timing(torch,
                         {name: (lambda x=x: op(x)) for name, (x, _) in layouts.items()}, masked.precision),
                       'fp32_precast_by_layout': timed(torch,
                         {name: (lambda x=x: fp32(x)) for name, (x, _) in precast.items()}, disabled)}
        results[op_name] = {'by_bf16_flag': reports, 'same_layout_cross_flag': compare_flags,
                            'fp32_before_round': stats(torch, full), 'fp32_rounded_bf16': stats(torch, rounded),
                            'fp32_same_layout_repeat_raw_exact': fp32_repeats,
                            'vs_rounded_fp32_bf16': vs_reference, 'cuda_timing_projection_only': profile}
    require(flag_get(torch) is initial_flag, 'case did not restore original reduction setting')
    return {'aligned_visible_input_raw_exact': True, 'native_compact_norm': input_norm,
            'flag_getters': seen_flags, 'entry_and_exit_flags_equal': True,
            'layouts': {name: {'shape': list(v.shape), 'stride': list(v.stride()), 'visible_rows': len(idx),
                               'blocked_rows': v.shape[0]*v.shape[1]-len(idx)} for name, (v, idx) in layouts.items()},
            'operators': results, 'cuda_timing_pack_only': timed(torch, pack) if timing else None}

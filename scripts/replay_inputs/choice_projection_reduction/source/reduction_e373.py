"""Matched generated reduction setting comparisons for the frozen E355 projection operator."""
from collections import Counter

from head_e355 import require
from history_e373 import METRICS
from projection_e355 import BATCHES, FAMILIES, LANES, _output_guard, compare, ops, same_bits


FRESH_SEED = 373113
PANEL_NAMES = ("original", "fresh")
MODES = ("on_initial", "off", "on_restored")
WIDTH_PAIRS = ((LANES[0], LANES[1]), (LANES[0], LANES[2]), (LANES[1], LANES[2]))


def fresh_states(torch, batch, hidden, a_and_b):
    require(batch in BATCHES and hidden >= 2 * batch and a_and_b.dtype == torch.bfloat16
            and a_and_b.device.type == "cpu" and a_and_b.shape == (2, hidden),
            "fresh_panel_geometry")
    first, second = a_and_b.float()
    sets = {}
    for index, key in enumerate(FAMILIES):
        family, scale = key
        gen = torch.Generator(device="cpu")
        gen.manual_seed(FRESH_SEED + 8191 * batch + 131 * index)
        if family == "factorized":
            basis = torch.randint(-16, 17, (1, hidden), generator=gen).float() / 16
            factor = torch.randint(2, 9, (batch, 1), generator=gen).float() / 8
            sign = 1 - 2 * torch.randint(0, 2, (batch, 1), generator=gen).float()
            x = (factor * sign) * basis * scale
        elif family == "random":
            x = torch.randn((batch, hidden), generator=gen, dtype=torch.float32) * scale
        else:
            x = torch.zeros((batch, hidden), dtype=torch.float32)
            sites = torch.randperm(hidden, generator=gen)[:2 * batch].reshape(batch, 2).tolist()
            for row, (a, b) in enumerate(sites):
                if family == "signed_zero":
                    x[row, row % 2::2] = -0.0
                elif family == "one_coordinate":
                    x[row, a] = 1.0 if row % 2 == 0 else -1.0
                elif family == "two_coordinate_cancellation":
                    x[row, a], x[row, b] = first[b], -first[a]
                elif family == "dyadic_small_margin":
                    x[row, a] = (first[b] - second[b]) * 2 ** -7
                    x[row, b] = -(first[a] - second[a]) * 2 ** -7
        recorded = x.to(torch.bfloat16).reshape(batch, 1, hidden).contiguous()
        require(recorded.is_contiguous() and bool(torch.isfinite(recorded).all()), "fresh_nonfinite_BF16")
        sets[key] = recorded
    return sets


def observe_case(torch, x, weight, packs):
    """Preserve E355's full, compact/compact/full, padded/padded/full call sequence."""
    functions = ops(torch, x, weight, packs)
    stock = functions[LANES[0]]()
    initial = stock
    shape = (x.shape[0], packs[0].shape[0])
    _output_guard(torch, stock, shape)
    result = {LANES[0]: initial.cpu()}
    diagnostics = {}
    anchor_stable = True
    for lane in LANES[1:]:
        candidate = functions[lane]()
        repeat = functions[lane]()
        next_stock = functions[LANES[0]]()
        for value in (candidate, repeat, next_stock):
            _output_guard(torch, value, shape)
        same_repeat = same_bits(torch, candidate, repeat)
        same_bracket = same_bits(torch, stock, next_stock)
        anchor_stable &= same_bits(torch, initial, next_stock)
        diagnostics[lane] = {**compare(torch, stock, candidate),
                             "same_shape_alternative_repeat_exact": same_repeat,
                             "stock_before_and_after_exact": same_bracket}
        result[lane] = candidate.cpu()
        stock = next_stock
    stable = anchor_stable and all(diagnostics[lane]["same_shape_alternative_repeat_exact"] for lane in LANES[1:])
    return result, diagnostics, stable


def reduction_sweep(matmul, synchronize, evaluate):
    name = "allow_bf16_reduced_precision_reduction"
    initial = getattr(matmul, name)
    require(initial is True, "untouched_reduction_setting_not_stock_True")
    blocks = {}
    try:
        for mode, proposed in zip(MODES, (True, False, True), strict=True):
            synchronize()
            if mode != "on_initial":
                setattr(matmul, name, proposed)
            require(getattr(matmul, name) is proposed, "BF16_reduction_mode_readback_mismatch")
            blocks[mode] = evaluate(mode)
            synchronize()
            require(getattr(matmul, name) is proposed, "BF16_reduction_mode_drift")
    finally:
        synchronize()
        if getattr(matmul, name) is not initial:
            setattr(matmul, name, initial)
        require(getattr(matmul, name) is initial, "BF16_reduction_mode_not_restored")
    return blocks


def historical_signature(diagnostics):
    return {lane: {field: diagnostics[lane][field] for field in METRICS} for lane in LANES[1:]}


def numeric(torch, reference, alternative):
    measures = compare(torch, reference, alternative)
    return {key: measures[key] for key in (
        "compared_values", "raw_BF16_bit_mismatch_count", "numeric_mismatch_count",
        "signed_zero_only_mismatch_count", "maximum_absolute_delta", "orders")}


def pair_key(a, b):
    return f"{b}_vs_{a}"


def grade_cell(torch, blocks):
    a = blocks["on_initial"]
    off = blocks["off"]
    restored = blocks["on_restored"]
    stock = a[LANES[0]]
    return {
        **{f"vs_untouched_full_on/{mode}/{lane}": numeric(torch, stock, blocks[mode][lane])
           for mode in MODES for lane in LANES},
        **{f"within_off/{pair_key(left, right)}": numeric(torch, off[left], off[right])
           for left, right in WIDTH_PAIRS},
        **{f"same_width_off_vs_on/{lane}": numeric(torch, a[lane], off[lane]) for lane in LANES},
        **{f"same_width_on_replay/{lane}": numeric(torch, a[lane], restored[lane]) for lane in LANES},
    }


def add_metrics(target, record):
    for key, val in record.items():
        if key == "maximum_absolute_delta":
            target[key] = max(target[key], val)
        elif key == "orders":
            for orientation, order in val.items():
                for metric, count in order.items():
                    target[f"{orientation}/{metric}"] += count
        else:
            target[key] += val


def totals(cells):
    values = {}
    for comparisons in cells:
        for key, record in comparisons.items():
            counter = values.setdefault(key, Counter())
            add_metrics(counter, record)
    return {key: dict(counter) for key, counter in values.items()}


def classify(comparisons, stable, old_ledger_exact):
    def bit_exact(key):
        return comparisons[key]["raw_BF16_bit_mismatch_count"] == 0

    reproducible = stable and all(bit_exact(f"same_width_on_replay/{lane}") for lane in LANES)
    old_scope_valid = reproducible and old_ledger_exact
    on_held_reference = {lane: bit_exact(f"vs_untouched_full_on/on_initial/{lane}") for lane in LANES[1:]}
    off_held_reference = {lane: bit_exact(f"vs_untouched_full_on/off/{lane}") for lane in LANES[1:]}
    within_off = {alt: bit_exact(f"within_off/{pair_key(LANES[0], alt)}") for alt in LANES[1:]}
    return {
        "all_measured_on_repeats_and_in_mode_repeats_exact": reproducible,
        "historical_E355_case_signatures_replayed_exact": old_ledger_exact,
        "scoped_numerical_mechanism_replay_complete": old_scope_valid,
        "untouched_full_on_vs_full_off_exact": bit_exact(f"same_width_off_vs_on/{LANES[0]}"),
        "within_off_full_vs_alternative_exact": within_off,
        "alternative_initial_on_vs_untouched_full_on_exact": on_held_reference,
        "alternative_off_vs_untouched_full_on_exact": off_held_reference,
        "alternative_off_generated_all_bit_candidates_for_separate_native_study":
            {key: old_scope_valid and passing for key, passing in off_held_reference.items()},
        "serving_replacement_or_latency_promoted": False,
    }

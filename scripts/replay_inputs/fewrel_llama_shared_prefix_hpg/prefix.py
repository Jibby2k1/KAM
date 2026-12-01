"""Exact-layout NVIDIA shared-prefix comparison for the registered FewRel Llama reader."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
ROUTES = ("full", "repeat", "expand")
CONTRASTS = (("repeat", "full"), ("expand", "full"), ("expand", "repeat"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def verify_source(directory, plan):
    pins = plan["pins"]
    require(digest(directory / "execution-seal.json") == pins["source_execution_seal_sha256"],
            "Inherited execution seal differs")
    require(digest(directory / "input-seal.json") == pins["source_input_seal_sha256"],
            "Inherited input seal differs")
    require(load(directory / "execution-seal.json")["files_sha256"]["score.py"] == pins["reader_code_sha256"]
            == digest(directory / "score.py"), "Inherited Reader differs")
    source = load(directory / "input-seal.json")
    require(source["files_sha256"]["private-natural-reader.json"] == pins["source_blind_sha256"]
            and not source["label_fields_present_in_reader"], "Inherited blind input seal differs")
    return source


def word_hash(salt, *parts):
    return sha256("|".join((salt, *(str(part) for part in parts))).encode()).digest()


def validate_quartet(rows):
    require(len(rows) == 4 and all(set(row) == {"prompt", "alignment"} and row["prompt"] for row in rows)
            and sorted(row["alignment"] for row in rows) == [-1, -1, 1, 1], "Invalid blind quartet")


def natural_panel(source, plan):
    source_spec = verify_source(source, plan)
    reader_file = source / "private-natural-reader.json"
    require(digest(reader_file) == plan["pins"]["source_blind_sha256"], "Blind source bytes differ")
    natural = load(reader_file)
    settings = plan["natural_selection"]
    families, n, salt = (settings[key] for key in ("families", "per_family", "salt"))
    require(set(natural) == set(families), "Unexpected source family set")
    picked = {}
    for family in families:
        pairs = natural[family]["literal"]
        require(len(pairs) == source_spec["natural_pairs_by_family"][family] == 24,
                "Unexpected intact pair count")
        indices = sorted(range(len(pairs)), key=lambda index: (word_hash(salt, "pair", family, index), index))[:n]
        selected = []
        for index in indices:
            require(len(pairs[index]) == 2, "Intact pair lacks two source quartets")
            rows = pairs[index][word_hash(salt, "source", family, index)[0] & 1]
            validate_quartet(rows)
            selected.append(rows)
        picked[family] = selected
    receipt = {
        "protocol_sha256": digest(HERE / "protocol.json"),
        "source_input_seal_sha256": plan["pins"]["source_input_seal_sha256"],
        "source_blind_sha256": plan["pins"]["source_blind_sha256"],
        "selected_blind_panel_sha256": sha256(canonical(picked)).hexdigest(),
        "distinct_source_pairs_by_family": {family: len(quartets) for family, quartets in picked.items()},
        "selected_quartets": sum(map(len, picked.values())),
        "gold_or_scores_opened": False,
        "model_loaded": False,
    }
    return picked, receipt


def reader_class(source):
    spec = importlib.util.spec_from_file_location("registered_fewrel_llama", source / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Reader


def common_prefix(ids):
    require(len(ids) == 4 and min(map(len, ids)) >= 2, "Prefix requires four valid input streams")
    cap = min(map(len, ids)) - 1
    for index in range(cap):
        if len({item[index] for item in ids}) != 1:
            return index
    return cap


def right_pad(torch, ids, pad, device, prefix=0):
    lengths = [len(row) for row in ids]
    width = max(lengths)
    require(min(lengths) > 0, "A row has no scoreable suffix")
    token_ids = torch.tensor([row + [pad] * (width - len(row)) for row in ids],
                             device=device, dtype=torch.long)
    # Transformers accepts the full prefix-plus-suffix shape for cache-backed attention.
    mask = torch.tensor([[1] * (prefix + length) + [0] * (width - length) for length in lengths],
                        device=device, dtype=torch.long)
    index = (torch.arange(len(ids), device=device), torch.tensor(lengths, device=device) - 1)
    return token_ids, mask, index


def positions(torch, start, width, device):
    return torch.arange(start, start + width, device=device, dtype=torch.long).unsqueeze(0)


def checked_layers(cache, expected_count, prefix_tokens):
    from transformers.cache_utils import DynamicCache, DynamicLayer

    require(type(cache) is DynamicCache and not cache.offloading and len(cache.layers) == expected_count,
            "Expected a resident, exact DynamicCache")
    require(all(type(layer) is DynamicLayer and layer.is_initialized
                and layer.keys.ndim == layer.values.ndim == 4
                and layer.keys.shape == layer.values.shape
                and layer.keys.shape[0] == 1 and layer.get_seq_length() == prefix_tokens
                for layer in cache.layers), "Expected initialized batch-one DynamicLayer KV")
    return cache.layers


def expand_cache(layers, batch):
    for layer in layers:
        layer.keys = layer.keys.expand(batch, -1, -1, -1)
        layer.values = layer.values.expand(batch, -1, -1, -1)


def run_ids(reader, ids, route, device, *, audit_cache=False):
    torch = reader.torch
    decoder = reader.model.model
    pad = reader.codec.pad_token_id
    with torch.inference_mode():
        if route == "full":
            token_ids, mask, index = right_pad(torch, ids, pad, device)
            hidden = decoder(input_ids=token_ids, attention_mask=mask, use_cache=False).last_hidden_state[index]
            audited = None
        else:
            prefix = common_prefix(ids)
            require(prefix > 0, "No exact shared token prefix")
            shared = torch.tensor([ids[0][:prefix]], device=device, dtype=torch.long)
            filled = decoder(input_ids=shared, attention_mask=torch.ones_like(shared), use_cache=True)
            cache = filled.past_key_values
            del filled
            layers = checked_layers(cache, reader.model.config.num_hidden_layers, prefix)
            if route == "repeat":
                cache.batch_repeat_interleave(4)
            else:
                require(route == "expand", "Unknown cache route")
                expand_cache(layers, 4)
            suffix = [row[prefix:] for row in ids]
            token_ids, mask, index = right_pad(torch, suffix, pad, device, prefix)
            out = decoder(input_ids=token_ids, attention_mask=mask,
                          position_ids=positions(torch, prefix, token_ids.shape[1], device),
                          past_key_values=cache, use_cache=True)
            hidden = out.last_hidden_state[index]
            audited = tuple((layer.keys, layer.values) for layer in layers) if audit_cache else None
        values = reader.model.lm_head(hidden)[:, reader.labels].contiguous()
        require(values.shape == (4, 2) and values.dtype == torch.bfloat16, "Expected BF16 A/B logits")
        bits = values.view(torch.int16).cpu().numpy().view(np.uint16)
    return bits, audited


def floats(bits):
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    require(np.isfinite(values).all(), "A/B output included an invalid BF16 value")
    return values.astype(np.float64)


def raw_equal(torch, first, second):
    return (first.shape == second.shape
            and torch.equal(first.contiguous().view(torch.int16), second.contiguous().view(torch.int16)))


def compare(first, second, alignment):
    first_values, second_values = floats(first), floats(second)
    margin1, margin2 = (value[:, 0] - value[:, 1] for value in (first_values, second_values))
    signs1, signs2 = np.sign(margin1), np.sign(margin2)
    differences = signs1 != signs2
    return {
        "bf16_bit_matches": int((first == second).sum()), "bf16_logit_values": first.size,
        "view_decision_or_tie_changes": int(differences.sum()),
        "view_tie_status_changes": int(((signs1 == 0) != (signs2 == 0)).sum()),
        "pooled_decision_or_tie_changed": int(np.sign(margin1 @ alignment) != np.sign(margin2 @ alignment)),
        "quartets_with_any_view_decision_or_tie_change": int(differences.any()),
        "max_absolute_logit_delta": float(np.max(abs(first_values - second_values))),
        "max_absolute_margin_delta": float(np.max(abs(margin1 - margin2))),
        "quartets": 1,
    }


def add_row(total, row):
    for key, value in row.items():
        if key.startswith("max_"):
            total[key] = max(value, total.get(key, 0.0))
        else:
            total[key] = total.get(key, 0) + value


def comparisons():
    return {f"{one}_vs_{two}": {} for one, two in CONTRASTS}


def add_all(totals, scores, alignment):
    for one, two in CONTRASTS:
        add_row(totals[f"{one}_vs_{two}"], compare(scores[one], scores[two], alignment))


def valid_mask_cells(torch, mask, prefix, widths):
    maximum = max(widths)
    kv_width = prefix + maximum
    if mask is None:
        # Pinned SDPA uses built-in causality for the full sequence, and an
        # unrestricted single query when all cached keys precede that query.
        require(len(set(widths)) == 1 and (prefix == 0 or maximum == 1),
                "SDPA omitted a required padded or offset visibility mask")
        return sum(widths) * kv_width
    require(mask.ndim == 4 and mask.shape[0] in (1, len(widths))
            and mask.shape[1] == 1 and mask.shape[2] in (1, maximum) and mask.shape[3] == kv_width,
            "SDPA visibility mask has the wrong key or query dimension")
    visible = mask if mask.dtype == torch.bool else mask == 0
    visible = visible.expand(len(widths), 1, maximum, kv_width).detach().cpu()
    for index, width in enumerate(widths):
        expected = torch.arange(kv_width)[None, :] <= torch.arange(prefix, prefix + width)[:, None]
        require(torch.equal(visible[index, 0, :width, :], expected),
                "Actual SDPA mask admits wrong keys or excludes the prefix")
    return sum(widths) * kv_width


def device_fixture(reader, source, plan, *, device="cuda", verify_reference=True):
    """Validate actual rotary ids and append results in the model path before timing."""
    source_spec = verify_source(source, plan)
    if verify_reference:
        generated_path = source / "generated-reader.json"
        require(digest(generated_path) == source_spec["files_sha256"]["generated-reader.json"],
                "Inherited authored reader input differs")
        rows = load(generated_path)["role_phrase"][0][0]
        validate_quartet(rows)
        reference, lengths = reader.forward(rows)
        ids = [reader.tokens(row) for row in rows]
        ours, _ = run_ids(reader, ids, "full", device)
        require(lengths == list(map(len, ids))
                and np.array_equal(floats(ours).astype(np.float32).view(np.uint32), reference.view(np.uint32)),
                "Full route differs from inherited Reader")
    torch = reader.torch
    rng = np.random.default_rng(plan["generated"]["seed"])
    stats, shapes = comparisons(), []
    captured, masks = [], []

    def capture_rope(_module, _args, kwargs):
        captured.append(kwargs["position_ids"].detach().cpu().tolist())

    def capture_mask(_module, _args, kwargs):
        masks.append(kwargs["attention_mask"])

    decoder = reader.model.model
    rope_hook = decoder.rotary_emb.register_forward_pre_hook(capture_rope, with_kwargs=True)
    mask_hook = decoder.layers[0].register_forward_pre_hook(capture_mask, with_kwargs=True)
    try:
        for prefix, widths in plan["generated"]["shapes_prefix_then_suffix_lengths"]:
            vocab = min(reader.model.config.vocab_size, 10000)
            require(vocab > 64, "Fixture requires enough unique token IDs")
            shared = rng.integers(16, vocab, size=prefix).tolist()
            ids = [shared + [32 + i] + rng.integers(16, vocab, size=width - 1).tolist()
                   for i, width in enumerate(widths)]
            require(common_prefix(ids) == prefix, "Fixture has unintended common prefix")
            scores, caches = {}, {}
            full_width = prefix + max(widths)
            checked_cells = 0
            for route in ROUTES:
                captured.clear()
                masks.clear()
                scores[route], caches[route] = run_ids(reader, ids, route, device, audit_cache=True)
                expected = ([[list(range(full_width))]] if route == "full"
                            else [[list(range(prefix))], [list(range(prefix, full_width))]])
                require(captured == expected, "Observed RoPE positions differ")
                if route == "full":
                    require(len(masks) == 1, "Full route did not expose one decoder mask")
                    checked_cells += valid_mask_cells(torch, masks[0], 0, [prefix + width for width in widths])
                else:
                    require(len(masks) == 2, "Prefix route did not expose two decoder masks")
                    checked_cells += valid_mask_cells(torch, masks[0], 0, [prefix])
                    checked_cells += valid_mask_cells(torch, masks[1], prefix, widths)
            stock, expanded = caches["repeat"], caches["expand"]
            require(len(stock) == len(expanded) == reader.model.config.num_hidden_layers,
                    "Generated device cache layer count differs")
            compared = 0
            for layer_stock, layer_expand in zip(stock, expanded, strict=True):
                for values_stock, values_expand in zip(layer_stock, layer_expand, strict=True):
                    require(values_stock.shape[0] == 4 and values_stock.shape[-2] == full_width
                            and values_stock.dtype == values_expand.dtype == torch.bfloat16,
                            "Generated device cache geometry differs")
                    require(raw_equal(torch, values_stock, values_expand),
                            "Expand changes generated BF16 KV bits")
                    compared += values_stock.numel()
            require(np.array_equal(scores["repeat"], scores["expand"]), "Expand changes generated BF16 A/B bits")
            cells = comparisons()
            add_all(cells, scores, np.array([1, -1, -1, 1]))
            add_all(stats, scores, np.array([1, -1, -1, 1]))
            shapes.append({"prefix_tokens": prefix, "suffix_lengths": widths, "raw_kv_elements_equal": compared,
                           "observed_rope_positions_exact": True, "valid_query_key_cells_checked": checked_cells,
                           "comparisons": cells})
            del caches, stock, expanded, layer_stock, layer_expand, values_stock, values_expand
    finally:
        rope_hook.remove()
        mask_hook.remove()
    return {"gate_passes": True, "full_inherited_reader_bits_exact": verify_reference, "comparisons": stats,
            "shapes": shapes, "raw_kv_elements_equal": sum(row["raw_kv_elements_equal"] for row in shapes)}


def cpu_fixture(plan):
    import torch
    from transformers import LlamaConfig
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask

    require(version("transformers") == plan["pins"]["transformers"], "CPU cache code version differs")
    config = LlamaConfig(num_hidden_layers=2, hidden_size=48, intermediate_size=96,
                         num_attention_heads=6, num_key_value_heads=3, vocab_size=96)
    config._attn_implementation = "sdpa"
    generator = torch.Generator(device="cpu").manual_seed(889761)
    elements, mask_cells = 0, 0
    rows_summary = []
    for prefix, widths in plan["generated"]["shapes_prefix_then_suffix_lengths"]:
        q_width = max(widths)
        cache_stock, cache_expand = DynamicCache(config=config), DynamicCache(config=config)
        originals, additions = [], []
        for layer in range(config.num_hidden_layers):
            pre = tuple(torch.randn((1, 3, prefix, 8), generator=generator).to(torch.bfloat16) for _ in range(2))
            pre[0].view(torch.int16)[0, 0, 0, 0] = -32768  # BF16 negative zero.
            new = tuple(torch.randn((4, 3, q_width, 8), generator=generator).to(torch.bfloat16) for _ in range(2))
            originals.append(cache_expand.update(*pre, layer))
            cache_stock.update(*pre, layer)
            additions.append(new)
        layers = checked_layers(cache_expand, config.num_hidden_layers, prefix)
        cache_stock.batch_repeat_interleave(4)
        expand_cache(layers, 4)
        for layer, old in zip(layers, originals, strict=True):
            for view, source in zip((layer.keys, layer.values), old, strict=True):
                require(view.stride(0) == 0 and view.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
                        and view.untyped_storage().nbytes() == source.numel() * source.element_size(),
                        "Expand did not alias exactly the original single-batch storage")
        _, padding, indices = right_pad(torch, [[9] * width for width in widths], 0, "cpu", prefix)
        require(indices[1].tolist() == [width - 1 for width in widths], "Padding readout index differs")
        absolute = positions(torch, prefix, q_width, "cpu")
        require(absolute.tolist() == [list(range(prefix, prefix + q_width))], "RoPE helper differs")
        for route_cache in (cache_stock, cache_expand):
            require(route_cache.get_query_offset(0) == prefix
                    and route_cache.get_mask_sizes(q_width, 0) == (prefix + q_width, 0),
                    "Cache exposes different offset or validity width")
            for index in range(config.num_hidden_layers):
                require(route_cache.get_seq_length(index) == prefix, "Layer cache length differs")
            mask = create_causal_mask(config, torch.zeros((4, q_width, 48), dtype=torch.bfloat16),
                                      padding, route_cache, absolute)
            mask_cells += valid_mask_cells(torch, mask, prefix, widths)
        for index, (old, new) in enumerate(zip(originals, additions, strict=True)):
            repeat = cache_stock.update(*new, index)
            expand = cache_expand.update(*new, index)
            for materialized, appended, source, extension in zip(repeat, expand, old, new, strict=True):
                expected = torch.cat((source.repeat(4, 1, 1, 1), extension), dim=-2)
                require(appended.is_contiguous() and source.shape[0] == 1 and appended.shape[-2] == prefix + q_width
                        and appended.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
                        and raw_equal(torch, materialized, appended) and raw_equal(torch, expected, appended),
                        "Raw CPU KV bits or final storage ownership differ")
                elements += appended.numel()
        rows_summary.append({"prefix": prefix, "suffix_lengths": widths})
    return {"passes": True, "torch": torch.__version__, "transformers": version("transformers"),
            "shapes": rows_summary, "raw_kv_elements_equal": elements, "valid_query_key_cells_checked": mask_cells}


def pair_ratio(pool, first, second, field, families, rng_draws):
    by_family = []
    for family in families:
        ratios = []
        for entries in pool[family]:
            numerator, denominator = (np.median([row[field] for row in entries[route]]) for route in (first, second))
            require(denominator > 0, "Cannot compute a ratio with zero baseline")
            ratios.append(numerator / denominator)
        by_family.append(ratios)
    raw = np.asarray(by_family)
    boot = np.take_along_axis(raw[None, :, :], rng_draws, axis=-1)
    ordered = np.quantile(np.median(boot, axis=(1, 2)), (0.025, 0.975))
    return {"median": float(np.median(raw)), "conditional_95pct": ordered.tolist()}


def measure(reader, rows, route, expected_lengths=None):
    cuda = reader.torch.cuda
    cuda.synchronize()
    allocated = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    before = perf_counter_ns()
    ids = [reader.tokens(row) for row in rows]
    result, _ = run_ids(reader, ids, route, "cuda")
    cuda.synchronize()
    elapsed = perf_counter_ns() - before
    peak = cuda.max_memory_allocated() - allocated
    lengths = list(map(len, ids))
    require(peak > 0 and (expected_lengths is None or lengths == expected_lengths),
            "Invalid incremental memory or inconsistent re-tokenization")
    return result, {"elapsed_ns": elapsed, "peak_incremental_bytes": peak}, lengths


def natural_timing(reader, panel, plan):
    settings = plan["timing"]
    families = plan["natural_selection"]["families"]
    entries = [(family, index) for family in families for index in range(len(panel[family]))]
    rng = np.random.default_rng(settings["order_seed"])
    base_order = {item: tuple(ROUTES[int(i)] for i in rng.permutation(3)) for item in entries}
    require(settings["warmups_per_quartet_per_route"] == 1 and settings["timed_repeats_per_quartet_per_route"] == 3,
            "Timing route rotation requires one warmup and three repeats")
    pool = {family: [{route: [] for route in ROUTES} for _ in panel[family]] for family in families}
    warm, timed = comparisons(), comparisons()
    shape = {}
    route_positions = Counter()
    for sweep in range(4):
        stage = warm if sweep == 0 else timed
        for i in rng.permutation(len(entries)):
            family, index = entries[int(i)]
            item = (family, index)
            rows = panel[family][index]
            shift = (sweep - 1) % 3
            route_order = base_order[item][shift:] + base_order[item][:shift]
            results = {}
            for order, route in enumerate(route_order):
                scores, metrics, lengths = measure(reader, rows, route, shape.get(item, (None, None))[0])
                if item not in shape:
                    ids = [reader.tokens(row) for row in rows]
                    prefix = common_prefix(ids)
                    require(prefix > 0 and lengths == list(map(len, ids)), "Invalid selected source token geometry")
                    shape[item] = (lengths, prefix)
                if sweep:
                    route_positions[(route, order)] += 1
                    pool[family][index][route].append(metrics)
                results[route] = scores
            add_all(stage, results, np.asarray([row["alignment"] for row in rows]))
        print(f"Completed natural {('warmup' if sweep == 0 else f'timing sweep {sweep}')} across {len(entries)} quartets",
              flush=True)
    require(all(count == len(entries) for count in route_positions.values()) and len(route_positions) == 9,
            "Route order was not balanced across natural repeats")
    raw = {route: [row for family in families for entry in pool[family] for row in entry[route]] for route in ROUTES}
    routes = {}
    for route, observations in raw.items():
        routes[route] = {"observations": len(observations)}
        for field in ("elapsed_ns", "peak_incremental_bytes"):
            numbers = [row[field] for row in observations]
            median, p95 = np.quantile(numbers, (0.5, 0.95))
            routes[route][field] = {"median": float(median), "p95": float(p95)}
    n = plan["natural_selection"]["per_family"]
    draws = np.random.default_rng(794115).integers(0, n, size=(8192, len(families), n))
    ratios = {f"{one}_vs_{two}": {
        field: pair_ratio(pool, one, two, field, families, draws)
        for field in ("elapsed_ns", "peak_incremental_bytes")} for one, two in CONTRASTS}
    lengths = [length for widths, _ in shape.values() for length in widths]
    fractions = [prefix / max(widths) for widths, prefix in shape.values()]
    return {"quartets": len(entries), "warmup_fidelity": warm, "timed_fidelity": timed,
            "prompt_token_range": [min(lengths), max(lengths)],
            "shared_prefix_fraction_of_longest_prompt_median": float(np.median(fractions)),
            "paired_ratios": ratios, "routes": routes}


def exact_everywhere(route, generated, natural):
    return all(row["bf16_bit_matches"] == row["bf16_logit_values"]
               and row["view_decision_or_tie_changes"] == row["pooled_decision_or_tie_changed"] == 0
               for row in (generated["comparisons"][route], natural["warmup_fidelity"][route],
                           natural["timed_fidelity"][route]))


def run(args, plan):
    cpu = cpu_fixture(plan)
    save(args.work / "cpu-fixture.json", cpu)
    panel, admission = natural_panel(args.source, plan)
    require(admission == load(HERE / "natural-selection-seal.json"), "Timing selection differs from prospectively sealed panel")
    reader = reader_class(args.source)(args.model)
    for name in ("torch", "transformers", "tokenizers"):
        require(reader.runtime[name] == plan["pins"][name], "Frozen NVIDIA runtime differs")
    require(reader.runtime["registered_model_pin"] == plan["pins"]["registered_model_pin_sha256"]
            and reader.model.config._attn_implementation == "sdpa"
            and next(reader.model.parameters()).dtype == reader.torch.bfloat16
            and not reader.model.training, "Frozen Llama model or precision differs")
    generated = device_fixture(reader, args.source, plan)
    save(args.work / "generated-fixture.json", generated)
    natural = natural_timing(reader, panel, plan)
    report = {
        "runtime": reader.runtime,
        "protocol_sha256": digest(HERE / "protocol.json"),
        "natural_selection_sha256": digest(HERE / "natural-selection-seal.json"),
        "cpu_fixture_sha256": digest(args.work / "cpu-fixture.json"),
        "generated_fixture_sha256": digest(args.work / "generated-fixture.json"),
        "natural": natural,
        "strict_exact_full_replacement_on_all_tested_inputs": {
            route: exact_everywhere(f"{route}_vs_full", generated, natural) for route in ("repeat", "expand")},
        "strict_exact_expand_vs_stock_on_all_tested_inputs": exact_everywhere("expand_vs_repeat", generated, natural),
        "natural_gold_or_prior_scores_opened": False,
    }
    save(args.work / "aggregate.json", report)
    print("Completed aggregate-only NVIDIA comparison.", flush=True)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, fields in (("select", ("source", "output")), ("cpu-fixture", ("output",)),
                          ("run", ("source", "model", "work"))):
        command = stages.add_parser(stage)
        for field in fields:
            command.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    plan = load(HERE / "protocol.json")
    if args.stage == "select":
        _, receipt = natural_panel(args.source, plan)
        save(args.output, receipt)
    elif args.stage == "cpu-fixture":
        result = cpu_fixture(plan)
        save(args.output, result)
        print(result)
    else:
        run(args, plan)


if __name__ == "__main__":
    main()

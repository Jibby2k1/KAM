"""Generated-only trace replay for E182 physical-vs-compacted Llama."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, plan, require, write
from compact import RESTRICTED, build_compact, support_audit
from distal_geometry import build
from geometry import mask
from legacy_runner import clear, peaks, runtime
from probe import full_fixture_rows
from run_compaction import loaders, score_rows
from runner import setup_inputs


ASSIGNMENTS = ((0, "untouched", "pretrained"),
               (731201, "lower_lr_kl05", "kam"),
               (731201, "lower_lr_kl05", "dot"))
BACKENDS = ("default_sdpa", "forced_math_sdpa")
WORD_NLL_GATE = .125
DEVICE_LIMIT = 80 * 2**30
APPLICATION_LIMIT = 600


def raw_bits(torch, tensor):
    kinds = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
             torch.float32: torch.int32, torch.float64: torch.int64}
    return tensor.contiguous().view(kinds[tensor.dtype])


def same_raw(torch, a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(raw_bits(torch, a), raw_bits(torch, b))


def differences(torch, a, b):
    require(a.device.type == b.device.type == "cpu" and a.ndim == 2 and a.numel() > 0
            and a.shape == b.shape and a.dtype == b.dtype, "Unaligned trace tensor")
    require(bool(torch.isfinite(a).all() and torch.isfinite(b).all()), "Nonfinite trace tensor")
    changed = raw_bits(torch, a) != raw_bits(torch, b)
    delta = (a.double() - b.double()).abs()
    return {"dtype": str(a.dtype), "compared_rows": a.shape[0], "features": a.shape[1],
            "coordinates": a.numel(), "changed_raw_bits": int(changed.sum()),
            "changed_raw_rows": int(changed.any(1).sum()),
            "changed_numeric_coordinates": int((delta != 0).sum()),
            "changed_numeric_rows": int((delta != 0).any(1).sum()), "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean())}


def trace(decoder, batch, mode, live):
    """Capture only visible original query rows, in fixed batch/original order."""
    torch, model = decoder.torch, decoder.model
    core = model.model
    handles = []
    activations = {}
    mask_checks = []
    row_checks = []
    expected_attention = mask(torch, live)
    select = live.nonzero(as_tuple=True)

    def save(name, tensor, target_projection=False):
        require(name not in activations, "Trace hook ran twice")
        if target_projection:
            a = tensor
        else:
            require(tensor.ndim == 3 and tensor.shape[:2] == live.shape, "Unexpected hook physical shape")
            a = tensor[select]
        activations[name] = a.detach().contiguous().cpu()

    def check_layer(_module, _args, kwargs):
        seen = kwargs["attention_mask"]
        require(seen.dtype == torch.bool and torch.equal(seen, expected_attention),
                "Model or layer received unexpected 4D causal key mask")
        require(torch.equal(kwargs["position_ids"], batch.positions), "Model or layer changed original positions")
        mask_checks.append(True)

    def input_check(module, args, kwargs):
        require(torch.equal(kwargs["input_ids"], batch.ids), "Model changed original token IDs")
        require(kwargs["use_cache"] is False, "Model used unexpected cache")
        check_layer(module, args, kwargs)
        row_checks.append(True)

    def after(module, name, *, prepend=False, target_projection=False):
        def hook(_module, _args, output):
            save(name, output, target_projection)
        handles.append(module.register_forward_hook(hook, prepend=prepend))

    def before(module, name):
        def hook(_module, args):
            save(name, args[0])
        handles.append(module.register_forward_pre_hook(hook))

    def rotary(_module, _args, outputs):
        save("rotary.cos", outputs[0])
        save("rotary.sin", outputs[1])

    try:
        handles.append(core.register_forward_pre_hook(input_check, with_kwargs=True))
        after(core.embed_tokens, "embedding")
        handles.append(core.rotary_emb.register_forward_hook(rotary))
        for i, layer in enumerate(core.layers):
            prefix = f"layer.{i:02d}."
            handles.append(layer.register_forward_pre_hook(check_layer, with_kwargs=True))
            after(layer.input_layernorm, prefix + "input_norm")
            attn = layer.self_attn
            after(attn.q_proj, prefix + "q_projection")
            after(attn.k_proj, prefix + "k_projection")
            after(attn.v_proj, prefix + "v_projection")
            before(attn.o_proj, prefix + "attention_before_o_proj")
            after(attn.o_proj, prefix + "output_projection")
            before(layer.post_attention_layernorm, prefix + "attention_residual")
            after(layer.post_attention_layernorm, prefix + "post_attention_norm")
            after(layer.mlp, prefix + "mlp")
            after(layer, prefix + "residual_before_adapter", prepend=True)
            after(layer, prefix + "residual_after_adapter")
        after(core.norm, "final_norm")
        after(model.lm_head, "target_logits", target_projection=True)
        logits = decoder.logits(batch, mode)
    finally:
        for handle in handles:
            handle.remove()
    require(len(activations) == 5 + 11 * len(core.layers) and len(row_checks) == 1
            and len(mask_checks) == 1 + len(core.layers), "Some registered sites were not reached")
    require(same_raw(torch, logits.cpu(), activations["target_logits"]), "Projection hook saw wrong logits")
    return logits, activations, len(mask_checks)


def compare_outputs(masked_decoder, compact_decoder, physical, compact, a, b):
    torch = masked_decoder.torch
    differences_at_head = differences(torch, a.cpu(), b.cpu())
    an, ap = masked_decoder.reduce(a, physical.gold)
    bn, bp = compact_decoder.reduce(b, compact.gold)
    token_loss_change = (an - bn).abs()
    before = score_rows(physical.counts, an, ap == physical.gold)
    after = score_rows(compact.counts, bn, bp == compact.gold)
    max_word_delta = max(abs(x[0] - y[0]) for x, y in zip(before, after, strict=True))
    disagrees = ap != bp

    route_gaps = []
    for logits in (a, b):
        top = logits.float().topk(2, dim=1).values
        gaps = top[:, 0] - top[:, 1]
        different_positions = gaps[disagrees]
        route_gaps.append({"tie_positions": int((gaps == 0).sum()),
                           "min_top2_gap": float(gaps.min()),
                           "max_top2_gap_at_disagreement": (float(different_positions.max())
                                                            if len(different_positions) else None)})
    return {"logits": differences_at_head, "target_count": len(ap),
            "max_token_nll_delta": float(token_loss_change.max()), "max_word_nll_delta": max_word_delta,
            "argmax_disagreements": int(disagrees.sum()),
            "physical_word_correct": sum(x[1] for x in before), "compact_word_correct": sum(x[1] for x in after),
            "max_word_nll_pass": max_word_delta <= WORD_NLL_GATE, "zero_argmax_changes_pass": not bool(disagrees.any()),
            "original_combined_pass": max_word_delta <= WORD_NLL_GATE and not bool(disagrees.any()),
            "physical_argmax_margin": route_gaps[0], "compact_argmax_margin": route_gaps[1]}


def diagnosis(masked_decoder, compact_decoder, pad, device, guard, publish_outcome):
    torch = masked_decoder.torch
    rows = full_fixture_rows(188123)
    physical = build(torch, rows, 64, pad, device)
    views = {}
    for mode in RESTRICTED:
        guard()
        packed = build_compact(torch, rows, pad, device, mode)
        support_audit(physical, packed, rows, mode)
        live = physical.local_keys if mode == "local" else physical.restored_keys[mode]
        require(tuple(physical.ids.shape) == (4, 64) and tuple(packed.ids.shape) == (4, 40)
                and bool((~packed.valid).any()), "Original generated geometry changed")
        for i in range(4):
            require(torch.equal(physical.positions[i, live[i]], packed.positions[i, packed.valid[i]])
                    and torch.equal(physical.ids[i, live[i]], packed.ids[i, packed.valid[i]]),
                    "Original visible positions or input IDs differ")
        require(torch.equal(physical.gold, packed.gold), "Generated gold changed")

        a, b = masked_decoder.logits(physical, mode), compact_decoder.logits(packed, "full")
        outcome = compare_outputs(masked_decoder, compact_decoder, physical, packed, a, b)
        if publish_outcome is not None:
            publish_outcome(mode, outcome)
        repeat_a = same_raw(torch, a, masked_decoder.logits(physical, mode))
        repeat_b = same_raw(torch, b, compact_decoder.logits(packed, "full"))
        modified = physical.ids.clone()
        dead = physical.valid & ~live
        modified[dead] = (modified[dead] % 37) + 100
        require(bool(dead.any()), "Dead-key mutation control was empty")
        mutation = same_raw(torch, a, masked_decoder.logits(physical, mode, override=modified))
        position_control = None
        if mode == "keep_a":
            wrong = build_compact(torch, rows, pad, device, mode, renumber=True)
            position_control = not same_raw(torch, b, compact_decoder.logits(wrong, "full"))

        guard()
        at, physical_trace, ac = trace(masked_decoder, physical, mode, live)
        bt, compact_trace, bc = trace(compact_decoder, packed, "full", packed.valid)
        check_a = same_raw(torch, a, at)
        check_b = same_raw(torch, b, bt)
        require(tuple(physical_trace) == tuple(compact_trace), "Trace site order differed")
        sites = []
        first_raw, first_numeric = None, None
        for name in physical_trace:
            diff = differences(torch, physical_trace[name], compact_trace[name])
            sites.append({"site": name, **diff})
            if first_raw is None and diff["changed_raw_bits"]:
                first_raw = name
            if first_numeric is None and diff["changed_numeric_coordinates"]:
                first_numeric = name
        views[mode] = {"physical_shape": list(physical.ids.shape), "compact_shape": list(packed.ids.shape),
                       "visible_queries_by_sequence": live.sum(1).cpu().tolist(), "logical_alignment_exact": True,
                       "original_visible_support_order_and_positions_exact": True,
                       "physical_model_and_layer_mask_checks": ac, "compact_model_and_layer_mask_checks": bc,
                       "masked_input_keys_mutation_raw_exact": mutation,
                       "renumbering_positive_control_changes_raw_bits": position_control,
                       "physical_repeat_raw_exact": repeat_a, "compact_repeat_raw_exact": repeat_b,
                       "physical_traced_logits_raw_exact": check_a, "compact_traced_logits_raw_exact": check_b,
                       "attribution_usable": repeat_a and repeat_b and check_a and check_b and mutation,
                       "first_raw_observed_drift": first_raw, "first_numeric_observed_drift": first_numeric,
                       "original_outcome": outcome, "sites": sites}
        del physical_trace, compact_trace, at, bt, a, b
    return views


def unavailable_math(error):
    return any(s in str(error).lower() for s in
               ("no available kernel", "no viable backend", "math attention is not supported",
                "math backend is not supported", "math attention is not available"))


def run_lane(torch, name, masked, compact, pad, device, guard, publish_outcome=None):
    require(name in BACKENDS, "Unknown diagnostic SDPA lane")
    if name == "default_sdpa":
        return {"status": "complete", "views": diagnosis(masked, compact, pad, device, guard, publish_outcome)}
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return {"status": "unavailable", "reason": "torch-math-context-unavailable"}
    try:
        with sdpa_kernel(SDPBackend.MATH):
            if device == "cuda":
                require(torch.backends.cuda.math_sdp_enabled() and not torch.backends.cuda.flash_sdp_enabled()
                        and not torch.backends.cuda.mem_efficient_sdp_enabled()
                        and not torch.backends.cuda.cudnn_sdp_enabled(), "Math-only SDPA switch did not take effect")
            return {"status": "complete", "views": diagnosis(masked, compact, pad, device, guard, publish_outcome)}
    except (RuntimeError, NotImplementedError) as error:
        if not unavailable_math(error):
            raise
        return {"status": "unavailable", "reason": "registered-sdpa-math-not-supported"}


def main(args):
    import torch

    started = monotonic()
    cfg = plan()
    _source, base, pins = setup_inputs(cfg)
    require(tuple(map(tuple, cfg["checkpoints"][:3])) == ASSIGNMENTS, "Matched first checkpoint pair changed")
    require(checked(HERE/"diagnostic-cpu.json", args.fixture)["all_pass"], "Generated CPU fixture required")
    require(digest(HERE/"DIAGNOSTIC_PROTOCOL.md") == args.protocol, "E186 protocol changed")
    args.work.mkdir(mode=0o700)
    observed = runtime(torch, args.model_root, cfg, base)
    torch.set_num_threads(1)
    flag_names = ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled")
    flags = {name: getattr(torch.backends.cuda, name)() for name in flag_names}

    def guard():
        require(monotonic() - started < APPLICATION_LIMIT, "E186 local application guard exhausted")
        require(torch.cuda.max_memory_reserved() <= DEVICE_LIMIT, "E186 GPU 80 GiB reserve cap exceeded")

    receipts, early_receipts = [], []
    for assignment in ASSIGNMENTS:
        guard()
        torch.cuda.reset_peak_memory_stats()
        masked, compact, pad, loads = loaders(args, cfg, pins, assignment)
        require(masked.model.dtype == torch.bfloat16 and masked.model.config._attn_implementation == "sdpa",
                "Actual historical model route ceased to be BF16 SDPA")
        for name in BACKENDS:
            guard()
            since = monotonic()

            def publish_outcome(mode, value):
                require(value["logits"]["dtype"] == "torch.bfloat16", "Actual target logits are not BF16")
                filename = f"early-{assignment[-1]}-{name}-{mode}.json"
                record = {"assignment": assignment, "lane": name, "mode": mode, "uninstrumented": value}
                early_receipts.append({"file": filename, "sha256": write(args.work/filename, record, sync=True)})

            result = run_lane(torch, name, masked, compact, pad, "cuda", guard, publish_outcome)
            torch.cuda.synchronize()
            guard()
            filename = assignment[-1]+"-"+name+".json"
            receipt = {"assignment": assignment, "lane": name, "load_s": loads, "diagnostic_elapsed_s": monotonic()-since,
                       "gpu_peak_since_checkpoint_load": peaks(torch), "result": result}
            receipts.append({"file": filename, "sha256": write(args.work/filename, receipt, sync=True)})
        masked.stack.close()
        del compact, masked
        clear(torch)
    write(args.work/"terminal.json", {"status": "generated-only-complete", "runtime": observed, "seed": 188123,
                                      "default_sdpa_candidate_flags": flags, "default_dispatch_observed": False,
                                      "native_input_interface": False, "held_wire_opened": False,
                                      "previous_e182_protocol_stop_unchanged": True, "receipts": receipts,
                                      "early_uninstrumented_receipts": early_receipts,
                                      "protocol_sha256": args.protocol, "cpu_fixture_sha256": args.fixture,
                                      "elapsed_s": monotonic()-started}, sync=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--fixture", required=True)
    main(parser.parse_args())

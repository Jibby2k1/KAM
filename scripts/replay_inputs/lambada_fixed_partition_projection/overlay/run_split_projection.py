"""Run the frozen E210 generated CUDA projection diagnostic on one registered GPU."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic


STUDY = "kam-e210-fixed-partition-bf16-projection-v1"
ORDERED_LANES = ("split", "e207_fused")
PHYSICAL_LAYOUTS = ("native64", "compact40_actual")
FIXTURE_CASES = ((1, 1, 7), (17, 33, 65), (33, 65, 63), (16, 129, 64))


def decide(cases):
    if len(cases) != 27:
        raise ValueError("Missing a registered real-weight generated case")
    timing = [case["timing"]["projection_only"] for case in cases if case["timing"] is not None]
    if len(timing) != 3:
        raise ValueError("Missing an untouched-seed timing view")
    exact = {
        lane: all(case["same_ptx_over_layouts"][lane]
                  and all(rep[lane] for rep in case["same_arm_repeats"].values())
                  and all(stats["changed_raw_bits"] == 0 for op in case["across_layouts"][lane].values()
                          for stats in op.values()) for case in cases)
        for lane in ORDERED_LANES
    }
    compatible = {
        lane: all(op[f"{lane}_vs_fp32"]["max_abs"] <= .0625
                  for case in cases for layout in case["within_layouts"].values() for op in layout.values())
        for lane in ORDERED_LANES
    }
    all_faster = all(t["compact40_actual/split"]["median_us"] < t["native64/stock"]["median_us"]
                     for t in timing)
    return {"cross_layout_bit_parity_and_repeat": exact, "rounded_fp32_compatibility": compatible,
            "compact_split_faster_than_native_stock_in_every_timed_view": all_faster,
            "isolated_split_opportunity": all(exact.values()) and all(compatible.values()) and all_faster}


def cuda_canary(torch):
    from diagnose import same_raw
    from split_projection import project

    cases = []
    for m, k, n in FIXTURE_CASES:
        x = ((torch.arange(m * k, device="cuda") % 9) - 4).reshape(m, k).bfloat16()
        weight = ((torch.arange(n * k, device="cuda") % 7) - 3).reshape(n, k).bfloat16()
        wide = torch.cat((x.new_zeros((13, k)), x, x.new_zeros((4, k))))
        reference = (x.float() @ weight.float().T).bfloat16()
        candidate, compact_ptx = project(torch, x, weight, record_kernel=True)
        padded, wide_ptx = project(torch, wide, weight, record_kernel=True)
        raw_reference = same_raw(torch, candidate, reference)
        tiny = (m,k,n) == (1,1,7)
        signed_zero_exception = False
        if tiny and not raw_reference:
            exact = torch.tensor([[12,8,4,0,-4,-8,-12]], device=x.device, dtype=x.dtype)
            a = candidate.contiguous().view(torch.int16)
            b = reference.contiguous().view(torch.int16)
            zero = exact == 0
            signed_zero_exception = (torch.equal(candidate,exact) and torch.equal(reference,exact)
                                     and torch.equal(a!=b,zero) and int((a ^ b)[zero].item()) == -32768)
        cases.append({"mkn": [m, k, n], "padded_rows": len(wide),
                      "exact_integer_reference": raw_reference or signed_zero_exception,
                      "raw_integer_reference": raw_reference,
                      "attested_tiny_signed_zero_exception_used": signed_zero_exception,
                      "exact_aligned_wide": same_raw(torch, candidate, padded[13:13+m]),
                      "shared_ptx": compact_ptx == wide_ptx, "split_ptx_sha256": compact_ptx})
    x = torch.tensor([[8192, 1, -8192, 1]], dtype=torch.bfloat16, device="cuda")
    w = torch.tensor([[4096, 1, 4096, 1]], dtype=torch.bfloat16, device="cuda")
    order_pass = same_raw(torch, project(torch, x, w), x.new_ones((1, 1)))
    passed = order_pass and all(case["exact_integer_reference"] and case["exact_aligned_wide"]
                                and case["shared_ptx"] for case in cases)
    return {"passed": passed, "cases": cases, "left_order_discriminator": order_pass}


def audit_case(torch, masked, compact, rows, mode, pad, modules, weights, fused, high,
               measure, record_first_dispatch):
    from common import require
    from diagnose import same_raw
    from fixed_projection import project as e207_fused
    from projection import OPS, PAIRS, compare, matrices, timed
    from split_projection import allocate, ordered_store, partial_sums, project as split

    layouts, _, _, packers = matrices(torch, masked, compact, rows, mode, pad, "cuda", False)
    x_native, i_native = layouts["native64"]
    ref = x_native.flatten(0, 1).index_select(0, i_native)
    require(all(same_raw(torch, x.flatten(0, 1).index_select(0, index), ref)
                for x, index in layouts.values()), "Aligned normalized inputs changed")
    widths = [w.shape[0] for w in weights]
    selected, ptx, repeats = {}, {}, {}
    projection_calls, timed_inputs = {}, {}
    first_dispatch = None

    for layout, (x, index) in layouts.items():
        flat = x.flatten(0, 1)
        precast = flat.float()

        def record(fn):
            if not (record_first_dispatch and layout == "native64"):
                return fn(torch, flat, fused, record_kernel=True), None
            torch.cuda.synchronize()
            start = monotonic()
            result = fn(torch, flat, fused, record_kernel=True)
            torch.cuda.synchronize()
            return result, monotonic() - start

        (fused_out, fused_hash), fused_first = record(e207_fused)
        (split_out, split_hash), split_first = record(split)
        if fused_first is not None:
            first_dispatch = {"e207_fused_wall_s": fused_first, "split_wall_s": split_first,
                              "includes_first_compile_cache_io_and_completion": True}
        ptx[layout] = {"e207_fused": fused_hash, "split": split_hash}

        def stock(x=x):
            return tuple(module(x).flatten(0, 1) for module in modules)

        def reference(precast=precast):
            return tuple((precast @ w.T).bfloat16() for w in high)

        values = {"stock": stock(), "e207_fused": fused_out.split(widths, dim=1),
                  "split": split_out.split(widths, dim=1), "fp32": reference()}
        repeated = {"stock": stock(), "e207_fused": e207_fused(torch, flat, fused).split(widths, dim=1),
                    "split": split(torch, flat, fused).split(widths, dim=1), "fp32": reference()}
        repeats[layout] = {lane: all(same_raw(torch, a, b) for a, b in zip(outputs, repeated[lane], strict=True))
                           for lane, outputs in values.items()}
        selected[layout] = {lane: [y.index_select(0, index) for y in outputs] for lane, outputs in values.items()}

        if measure and layout in PHYSICAL_LAYOUTS:
            projection_calls[f"{layout}/stock"] = stock
            projection_calls[f"{layout}/e207_fused"] = lambda flat=flat: e207_fused(torch, flat, fused)
            projection_calls[f"{layout}/split"] = lambda flat=flat: split(torch, flat, fused)
            timed_inputs[layout] = flat

    across = {lane: {op: {pair: compare(torch, selected[a][lane][j], selected[b][lane][j])
                          for pair, (a, b) in PAIRS.items()} for j, op in enumerate(OPS)}
              for lane in ("stock", "e207_fused", "split", "fp32")}
    comparisons = (("split", "e207_fused"), ("split", "stock"), ("split", "fp32"),
                   ("e207_fused", "stock"), ("e207_fused", "fp32"), ("stock", "fp32"))
    within = {layout: {op: {f"{a}_vs_{b}": compare(torch, lanes[a][j], lanes[b][j]) for a, b in comparisons}
                       for j, op in enumerate(OPS)} for layout, lanes in selected.items()}
    # Run the registered six-way comparison before the secondary two-kernel attribution.
    if measure:
        require(len(projection_calls) == 6, "Rotating event arm count changed")
        primary = timed(torch, projection_calls)
        stage_calls, memory = {}, {}
        for layout, flat in timed_inputs.items():
            partial, result = allocate(torch, flat, fused)
            partial_sums(flat, fused, partial)
            stage_calls[f"{layout}/partial_sums_preallocated"] = (
                lambda flat=flat, partial=partial: partial_sums(flat, fused, partial))
            stage_calls[f"{layout}/ordered_store_preallocated"] = (
                lambda partial=partial, result=result: ordered_store(partial, result))
            scratch = partial.numel() * partial.element_size()
            memory[layout] = {"physical_shape": list(flat.shape), "output_shape": list(result.shape),
                              "split_scratch_shape": list(partial.shape), "split_scratch_bytes": scratch,
                              "logical_scratch_write_read_bytes": 2 * scratch,
                              "bf16_output_bytes": result.numel() * result.element_size()}
        timing = {"projection_only": primary,
                  "stages_preallocated_independent": timed(torch, stage_calls),
                  "packing_only": timed(torch, packers), "logical_memory": memory}
    else:
        timing = None
    return {"aligned_input_raw_exact": True, "compiled_ptx_sha256": ptx,
            "same_ptx_over_layouts": {lane: len({v[lane] for v in ptx.values()}) == 1 for lane in ORDERED_LANES},
            "same_arm_repeats": repeats, "across_layouts": across, "within_layouts": within,
            "timing": timing, "first_production_jit_dispatch": first_dispatch}


def main(args):
    import torch
    import triton

    from common import HERE, checked, digest, key, plan, require, write
    from compact import RESTRICTED
    from diagnose import ASSIGNMENTS
    from legacy_runner import clear, peaks, runtime
    from probe import full_fixture_rows
    from run_compaction import loaders
    from run_projection import SEEDS
    from runner import setup_inputs

    started = monotonic()
    cfg = plan()
    _, base, pins = setup_inputs(cfg)
    require(tuple(map(tuple, cfg["checkpoints"][:3])) == ASSIGNMENTS, "Wrong registered checkpoints")
    require(digest(HERE / "FIXED_PARTITION_PROTOCOL.md") == args.protocol, "Changed prospective protocol")
    require(checked(HERE / "split-cpu-fixture.json", args.cpu_fixture)["passed"], "CPU fixture missing")
    require(triton.__version__ == "3.4.0" and torch.version.cuda == "12.8", "Changed compiler or CUDA release")
    env = runtime(torch, args.model_root, cfg, base)
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "Vendor control differs from registered stock precision")
    torch.set_num_threads(1)
    args.work.mkdir(mode=0o700)

    def guard():
        require(monotonic() - started < 720, "Application wall cap exceeded")
        require(max(peaks(torch).values()) <= 80 * 2**30, "Allocator exceeded 80 GiB")

    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        canary = cuda_canary(torch)
    canary_pin = write(args.work / "canary.json", canary, sync=True)
    require(canary["passed"], "Generated CUDA canary failed")
    cases, work = [], {}
    for assignment in ASSIGNMENTS:
        guard()
        masked, compact, pad, load_seconds = loaders(args, cfg, pins, assignment)
        layer = masked.model.model.layers[0].self_attn
        modules = (layer.q_proj, layer.k_proj, layer.v_proj)
        weights = tuple(module.weight for module in modules)
        require(tuple(w.shape for w in weights) == ((4096, 4096), (1024, 4096), (1024, 4096))
                and all(module.bias is None and w.is_contiguous() and w.dtype == torch.bfloat16
                        for module, w in zip(modules, weights, strict=True)), "Changed QKV weight layout")
        by_seed = {}
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            torch.cuda.synchronize()
            start = monotonic()
            fused = torch.cat(weights, dim=0)
            torch.cuda.synchronize()
            cat_seconds = monotonic() - start
            high = tuple(w.float() for w in weights)
            for seed in SEEDS:
                rows = full_fixture_rows(seed)
                current = {}
                for view in RESTRICTED:
                    guard()
                    measure = assignment == ASSIGNMENTS[0] and seed == SEEDS[0]
                    case = audit_case(torch, masked, compact, rows, view, pad, modules, weights, fused, high,
                                      measure, measure and view == RESTRICTED[0])
                    current[view] = case
                    cases.append(case)
                by_seed[str(seed)] = current
        guard()
        tag = key(assignment)
        work[tag] = write(args.work / f"projection-{tag}.json", {
            "assignment": assignment, "by_seed": by_seed, "model_load_s": load_seconds,
            "cat_wall_s": cat_seconds, "fused_duplicate_bf16_weight_bytes": fused.numel() * fused.element_size(),
            "rounded_fp32_control_weight_bytes": sum(w.numel() * w.element_size() for w in high),
            "allocator_peak_with_model_control_and_scratch": peaks(torch),
        }, sync=True)
        masked.stack.close()
        del masked, compact, layer, modules, weights, fused, high
        clear(torch)

    decision = decide(cases)
    ptx_controls = {lane: {by_layout[lane] for c in cases for by_layout in c["compiled_ptx_sha256"].values()}
                    for lane in ORDERED_LANES}
    production_shared = all(len(digests) == 1 for digests in ptx_controls.values())
    decision["same_production_ptx_across_all_models_views_and_seeds"] = production_shared
    decision["isolated_split_opportunity"] &= production_shared
    write(args.work / "terminal.json", {
        "study": STUDY, "status": "generated-only-complete", "cases": len(cases), "decisions": decision,
        "runtime": {**env, "triton": triton.__version__, "cuda": torch.version.cuda},
        "cuda_canary_sha256": canary_pin, "protocol_sha256": args.protocol,
        "cpu_fixture_sha256": args.cpu_fixture, "work_sha256s": work,
        "native_wire_accepted": False, "native_timing": False, "elapsed_s": monotonic() - started,
    }, sync=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model-root", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--protocol", required=True)
    p.add_argument("--cpu-fixture", required=True)
    main(p.parse_args())

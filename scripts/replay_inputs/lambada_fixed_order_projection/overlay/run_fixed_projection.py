"""Check compiled and numerical layout stability of a fixed projection schedule."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, plan, require, write
from compact import RESTRICTED
from diagnose import ASSIGNMENTS, same_raw
from fixed_projection import project
from legacy_runner import clear, peaks, runtime
from probe import full_fixture_rows
from projection import OPS, PAIRS, compare, matrices, timed
from run_compaction import loaders
from run_projection import SEEDS
from runner import setup_inputs


STUDY = "kam-e207-fixed-order-bf16-projection-v1"


def cuda_canary(torch):
    rows, features, outputs = 17, 33, 65
    x = ((torch.arange(rows * features, device="cuda") % 9) - 4).reshape(rows, features).bfloat16()
    weight = ((torch.arange(outputs * features, device="cuda") % 7) - 3).reshape(outputs, features).bfloat16()
    wide = torch.cat((x.new_zeros((15, features)), x, x.new_zeros((1, features))), dim=0)
    candidate, first = project(torch, x, weight, record_kernel=True)
    other, second = project(torch, wide, weight, record_kernel=True)
    reference = (x.float() @ weight.float().T).bfloat16()
    require(same_raw(torch, candidate, reference) and same_raw(torch, candidate, other[15:32])
            and first == second, "Generated integer arithmetic, shape padding or compiled digest broke")
    return {"shape": [rows, features, outputs], "wider_rows": len(wide),
            "exact_rounded_reference": True, "exact_wider_rows": True, "shared_ptx_sha256": first}


def make_calls(torch, x, modules, weights, fused, high):
    flat = x.flatten(0, 1)
    prepared = flat.float()
    return (
        lambda: tuple(module(x).flatten(0, 1) for module in modules),
        lambda: tuple(project(torch, flat, weight) for weight in weights),
        lambda: project(torch, flat, fused),
        lambda: tuple((prepared @ w.T).to(torch.bfloat16) for w in high),
    )


def audit_case(torch, masked, compact, rows, mode, pad, modules, weights, fused, high, measure):
    layouts, _, _, packers = matrices(torch, masked, compact, rows, mode, pad, "cuda", False)
    ref = layouts["native64"][0].flatten(0, 1).index_select(0, layouts["native64"][1])
    require(all(same_raw(torch, x.flatten(0, 1).index_select(0, index), ref)
                for x, index in layouts.values()), "Visible normalized inputs changed")
    widths = tuple(w.shape[0] for w in weights)
    lanes = ("stock", "triton_separate", "triton_fused", "rounded_fp32")
    reference = {}
    compiled = {}
    repeats = {}
    operations = {}

    for name, (x, index) in layouts.items():
        calls = make_calls(torch, x, modules, weights, fused, high)
        stock, separate, combined, fp32 = calls
        flat = x.flatten(0, 1)
        raw = tuple(project(torch, flat, w, record_kernel=True) for w in (*weights, fused))
        compiled[name] = [h for _, h in raw]
        original, higher = stock(), fp32()
        distinct = tuple(y for y, _ in raw[:len(OPS)])
        split = raw[-1][0].split(widths, dim=1)
        original_rows = (original, distinct, split, higher)
        repeated = (stock(), separate(), combined().split(widths, dim=1), fp32())
        repeats[name] = {lane: all(same_raw(torch, a, b) for a, b in zip(out, rep, strict=True))
                         for lane, out, rep in zip(lanes, original_rows, repeated, strict=True)}
        reference[name] = {lane: [y.index_select(0, index) for y in out]
                           for lane, out in zip(lanes, original_rows, strict=True)}
        if measure and name in ("native64", "compact40_actual"):
            operations.update({f"{name}/{lane}": fn for lane, fn in zip(lanes, calls, strict=True)})

    across = {}
    same = {}
    for j, op in enumerate(OPS):
        across[op] = {lane: {p: compare(torch, reference[left][lane][j], reference[right][lane][j])
                            for p, (left, right) in PAIRS.items()} for lane in lanes}
        same[op] = {name: {
            "separate_vs_fused": compare(torch, d["triton_separate"][j], d["triton_fused"][j]),
            "separate_vs_stock": compare(torch, d["triton_separate"][j], d["stock"][j]),
            "fused_vs_stock": compare(torch, d["triton_fused"][j], d["stock"][j]),
            "separate_vs_fp32": compare(torch, d["triton_separate"][j], d["rounded_fp32"][j]),
            "fused_vs_fp32": compare(torch, d["triton_fused"][j], d["rounded_fp32"][j]),
        } for name, d in reference.items()}
    speed = {"projection_only": timed(torch, operations, nullcontext),
             "packing_only": timed(torch, packers, nullcontext)} if measure else None
    return {"input_rows_exact": True, "compiled_ptx_by_layout": compiled,
            "identical_ptx_by_layout": len({tuple(v) for v in compiled.values()}) == 1,
            "same_arm_layout_repeats": repeats, "across_layouts": across, "within_layouts": same, "timing": speed}


def all_layout_pass(cases, lane):
    return all(c["identical_ptx_by_layout"] and all(by[lane] for by in c["same_arm_layout_repeats"].values())
               and all(stats["changed_raw_bits"] == 0 for op in c["across_layouts"].values()
                       for stats in op[lane].values()) for c in cases)


def main(args):
    import torch
    import triton

    started = monotonic()
    cfg = plan()
    _, base, pins = setup_inputs(cfg)
    require(tuple(map(tuple, cfg["checkpoints"][:3])) == ASSIGNMENTS, "Wrong frozen assignments")
    require(digest(HERE / "FIXED_PROJECTION_PROTOCOL.md") == args.protocol, "Changed prospective protocol")
    require(checked(HERE / "cpu-fixture.json", args.cpu_fixture)["passed"], "CPU canary was not certified")
    require(triton.__version__ == "3.4.0", "Wrong registered Triton compiler")
    env = runtime(torch, args.model_root, cfg, base)
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "Vendor control differs from the stock flag")
    torch.set_num_threads(1)
    args.work.mkdir(mode=0o700)

    def guard():
        require(monotonic() - started < 720, "Application wall cap exceeded")
        require(max(peaks(torch).values()) <= 80 * 2**30, "Projection GPU memory cap exceeded")

    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        canary = cuda_canary(torch)
    recorded = {}
    groups = []
    for assignment in ASSIGNMENTS:
        guard()
        torch.cuda.reset_peak_memory_stats()
        masked, compact, pad, load_time = loaders(args, cfg, pins, assignment)
        layer = masked.model.model.layers[0].self_attn
        modules = tuple(getattr(layer, name) for name in OPS)
        weights = tuple(module.weight for module in modules)
        require(all(w.is_contiguous() and w.dtype == torch.bfloat16 and module.bias is None
                    for module, w in zip(modules, weights, strict=True)), "Unexpected projection geometry")
        require(tuple(w.shape for w in weights) == ((4096, 4096), (1024, 4096), (1024, 4096)),
                "Unexpected feature dimensions")
        tag = key(assignment)
        case_rows = {}
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            torch.cuda.synchronize()
            start = monotonic()
            fused = torch.cat(weights, dim=0)
            torch.cuda.synchronize()
            fused_time = monotonic() - start
            high = tuple(w.float() for w in weights)
            for seed in SEEDS:
                rows = full_fixture_rows(seed)
                case_rows[str(seed)] = {}
                for view in RESTRICTED:
                    guard()
                    measure = assignment == ASSIGNMENTS[0] and seed == SEEDS[0]
                    case_rows[str(seed)][view] = audit_case(torch, masked, compact, rows, view, pad,
                                                          modules, weights, fused, high, measure)

        guard()
        groups.extend(c for g in case_rows.values() for c in g.values())
        pack = {"by_seed": case_rows, "assignment": assignment, "model_load_s": load_time,
                "concatenation_wall_s": fused_time, "fused_duplicate_weight_bytes": fused.numel() * fused.element_size(),
                "peak": peaks(torch)}
        recorded[tag] = write(args.work / f"projection-{tag}.json", pack, sync=True)
        masked.stack.close()
        del masked, compact, modules, layer, weights, fused, high
        clear(torch)

    require(len(groups) == 27, "Missing registered shape comparison")
    separate_exact = all_layout_pass(groups, "triton_separate")
    fused_exact = all_layout_pass(groups, "triton_fused")
    high_compatible = all(max(d[k]["max_abs"] for k in ("separate_vs_fp32", "fused_vs_fp32")) <= .0625
                          for c in groups for op in c["within_layouts"].values() for d in op.values())
    speed = [c["timing"]["projection_only"] for c in groups if c["timing"] is not None]
    require(len(speed) == 3, "Timing set changed")
    isolated_win = all(t["compact40_actual/triton_fused"]["median_us"] < t["native64/stock"]["median_us"] for t in speed)
    write(args.work / "terminal.json", {
        "study": STUDY, "status": "generated-only-complete", "runtime": {**env, "triton": triton.__version__},
        "cases": len(groups), "cuda_canary": canary, "work_sha256s": recorded,
        "decisions": {"separate_cross_layout_exact": separate_exact, "fused_cross_layout_exact": fused_exact,
                      "rounded_fp32_compatibility": high_compatible,
                      "isolated_fused_opportunity": separate_exact and fused_exact and high_compatible and isolated_win},
        "native_wire_accepted": False, "native_timing": False, "protocol_sha256": args.protocol,
        "cpu_fixture_sha256": args.cpu_fixture,
        "elapsed_s": monotonic() - started,
    }, sync=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model-root", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--protocol", required=True)
    p.add_argument("--cpu-fixture", required=True)
    main(p.parse_args())

"""Measure CUDA launch-symbol sets for isolated stock BF16 projections."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, plan, require, write
from compact import RESTRICTED
from diagnose import ASSIGNMENTS, same_raw
from legacy_runner import peaks, runtime
from probe import full_fixture_rows
from projection import OPS, compare, matrices
from run_compaction import loaders
from runner import setup_inputs


SHAPES = ("native64", "compact40_scatter", "wide64_prefix")
FLAGS = (True, False)
RUNS = 2
STUDY = "kam-e212-generated-bf16-kernel-symbol-audit-v1"


def attached(root):
    """Collect correlated device launch events only inside the annotated CPU subtree."""
    pending = [root]
    names = Counter()
    cpu = set()
    seen = set()
    while pending:
        item = pending.pop()
        require(id(item) not in seen, "Unexpected cyclic event tree")
        seen.add(id(item))
        if item is not root:
            cpu.add(item.name)
        for event in item.kernels:
            clean = event.name
            require(isinstance(clean, str) and 0 < len(clean) < 2048 and all(ch.isprintable() for ch in clean),
                    "Invalid device kernel name")
            names[clean] += 1
        pending.extend(item.cpu_children)
    return dict(sorted(names.items())), sorted(cpu)


def capture(torch, modules, layouts, turn):
    from torch.profiler import ProfilerActivity, profile

    options = (True, False) if turn == 0 else (False, True)
    records = {}
    cuda_defaults = torch.backends.cuda.matmul
    original = cuda_defaults.allow_bf16_reduced_precision_reduction
    try:
        for flag in options:
            cuda_defaults.allow_bf16_reduced_precision_reduction = flag
            require(cuda_defaults.allow_bf16_reduced_precision_reduction == flag, "BF16 flag write did not persist")
            for shape in SHAPES:
                for op, module in zip(OPS, modules, strict=True):
                    torch.cuda.synchronize()
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
                                 with_stack=False, profile_memory=False) as profiler:
                        result = module(layouts[shape][0])
                        torch.cuda.synchronize()
                    require(result.dtype == torch.bfloat16, "Unexpected measured projection output type")
                    events = profiler.events()
                    device = Counter(e.name for e in events if str(e.device_type).endswith(".CUDA"))
                    require(all(isinstance(n, str) and 0 < len(n) < 2048 and all(ch.isprintable() for ch in n)
                                for n in device), "Invalid device kernel name")
                    cpu = {e.name for e in events if e.name.startswith("aten::")}
                    correlated = [attached(e)[0] for e in events if e.name == "aten::mm"]
                    records[f"e212/{int(flag)}/{shape}/{op}"] = {
                        "device_kernel_counts": dict(sorted(device.items())),
                        "cpu_ops": sorted(cpu), "correlated_aten_mm_cuda_names": correlated,
                    }
    finally:
        cuda_defaults.allow_bf16_reduced_precision_reduction = original
    require(cuda_defaults.allow_bf16_reduced_precision_reduction == original, "BF16 profiler scope was not restored")
    return records


def analyze(torch, modules, layouts):
    cuda_defaults = torch.backends.cuda.matmul
    original = cuda_defaults.allow_bf16_reduced_precision_reduction
    values = {}
    try:
        for flag in FLAGS:
            cuda_defaults.allow_bf16_reduced_precision_reduction = flag
            for shape in SHAPES:
                x, index = layouts[shape]
                for op, module in zip(OPS, modules, strict=True):
                    a, b = module(x), module(x)
                    require(same_raw(torch, a, b), "Same-shape repeat was not exact")
                    values[flag, shape, op] = a.flatten(0, 1).index_select(0, index)
    finally:
        cuda_defaults.allow_bf16_reduced_precision_reduction = original
    return {op: {str(flag).lower(): compare(torch, values[flag, "compact40_scatter", op],
                                                     values[flag, "wide64_prefix", op])
                 for flag in FLAGS} for op in OPS}


def fixture():
    from types import SimpleNamespace as N
    kernel = lambda name: N(name=name)
    child = N(name="aten::mm", kernels=[kernel("gemm"), kernel("gemm")], cpu_children=[])
    parent = N(name="aten::linear", kernels=[], cpu_children=[child])
    root = N(name="e212/test", kernels=[kernel("conversion")], cpu_children=[parent])
    require(attached(root) == ({"conversion": 1, "gemm": 2}, ["aten::linear", "aten::mm"]),
            "Profiler correlation fixture rejected counts")
    child.cpu_children.append(root)
    try:
        attached(root)
    except ValueError:
        return {"passed": True, "valid_nested_counts": True, "cyclic_tree_rejected": True}
    raise ValueError("Profiler fixture accepted an invalid event tree")


def main(args):
    if args.fixture_output:
        print(write(args.fixture_output, fixture(), sync=True))
        return
    import torch

    cfg = plan()
    _, meta, pins = setup_inputs(cfg)
    require(digest(HERE / "VENDOR_DISPATCH_PROTOCOL.md") == args.protocol and
            checked(HERE / "trace-cpu-fixture.json", args.cpu_fixture)["passed"], "Changed source or fixture")
    env = runtime(torch, args.model_root, cfg, meta)
    require(ASSIGNMENTS[0] == tuple(cfg["checkpoints"][0]), "Wrong frozen stock assignment")
    started = monotonic()
    args.work.mkdir(mode=0o700)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    masked, compact, pad, _ = loaders(args, cfg, pins, ASSIGNMENTS[0])
    layer = masked.model.model.layers[0].self_attn
    modules = tuple(getattr(layer, op) for op in OPS)
    by_view = {}
    rows = full_fixture_rows(188123)
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        for view in RESTRICTED:
            layouts, _, _, _ = matrices(torch, masked, compact, rows, view, pad, "cuda", False)
            expected = layouts["native64"][0].flatten(0, 1).index_select(0, layouts["native64"][1])
            require(all(same_raw(torch, layouts[s][0].flatten(0, 1).index_select(0, layouts[s][1]), expected)
                        for s in SHAPES), "Different visible rows in matched projection inputs")
            scores = analyze(torch, modules, layouts)
            captures = [capture(torch, modules, layouts, turn) for turn in range(RUNS)]
            by_view[view] = {"numeric_width_only_counts": scores, "captures": captures,
                             "all_device_kernels_observed": all(v["device_kernel_counts"] for c in captures for v in c.values()),
                             "repeated_counts_exact": {n: captures[0][n]["device_kernel_counts"] == captures[1][n]["device_kernel_counts"]
                                                       for n in captures[0]}}
    peak = peaks(torch)
    require(monotonic() - started < 600 and max(peak.values()) <= 80 * 2**30, "Trace job exceeded limits")
    events_complete = all(z["all_device_kernels_observed"] for z in by_view.values())
    repeats_exact = all(all(z["repeated_counts_exact"].values()) for z in by_view.values())
    result = {"study": STUDY, "status": "generated-trace-complete" if events_complete and repeats_exact else "partial-trace",
              "native_wire_accepted": False, "runtime": {**env, "cuda": torch.version.cuda},
              "events_complete": events_complete, "stable_repeat_counts": repeats_exact,
              "by_view": by_view, "peak": peak, "protocol_sha256": args.protocol,
              "cpu_fixture_sha256": args.cpu_fixture, "elapsed_seconds": monotonic() - started,
              "collection_amendment_sha256": digest(HERE / "PROFILE_COLLECTION_AMENDMENT.md")}
    print(write(args.work / "terminal.json", result, sync=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--protocol")
    p.add_argument("--cpu-fixture")
    p.add_argument("--fixture-output", type=Path)
    main(p.parse_args())

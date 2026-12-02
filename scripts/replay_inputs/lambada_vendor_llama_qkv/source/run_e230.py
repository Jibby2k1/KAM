"""Run E230 projection-only timing and exactness on the generated E192 carriers."""
from argparse import ArgumentParser
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import monotonic

from common import digest, plan, read, write
from compact import RESTRICTED
from legacy_runner import peaks, runtime
from probe import full_fixture_rows
from projection import matrices
from run_compaction import loaders
from runner import setup_inputs

from geometry_e230 import (K, LAYOUTS, N, OPS, PARTS, ROWS, WORKSPACE, compare_paths, is_exact,
                           need, pack, raw, selected, unpack, view_rows)

HERE = Path(__file__).resolve().parent
STUDY = "E230"
ASSIGNMENT = (0, "untouched", "pretrained")
E218_REF_SHA = "9116f95e770ca347348ad3128c1acf966d09d4b5b27481835b9be593d3d6c488"
GENERATED_TOKENS_SHA = "4f80167ec50002ee8bd2668a06e06655d50da11a52f39255657b8503855820b0"
SEED = 188123
REPEATS = 3
BLOCKS = 16
CALLS = 16


class Bridge:
    def __init__(self, library):
        self.api = c.CDLL(str(library))
        ptr = c.c_void_p
        self._runtime = self.define("runtime", c.c_int, c.POINTER(c.c_int),
                                    c.POINTER(c.c_char_p), c.POINTER(c.c_char_p))
        self._create = self.define("create", c.c_int, ptr, c.POINTER(ptr),
                                   c.POINTER(c.c_int), c.POINTER(c.c_ulonglong))
        self._bind = self.define("bind", c.c_int, ptr, c.c_int, ptr, ptr, ptr, ptr, ptr)
        self._launch = self.define("launch", c.c_int, ptr, c.c_int)
        self._unbind = self.define("unbind", c.c_int, ptr)
        self._confirm = self.define("confirm", c.c_int, ptr)
        self._close = self.define("close", None, ptr)
        self._error = self.define("error", c.c_char_p)
        self.handle = ptr()

    def define(self, name, result, *args):
        fn = getattr(self.api, f"e230_{name}")
        fn.argtypes, fn.restype = args, result
        return fn

    def checked(self, status):
        need(status == 0, f"CUDA bridge: {self._error().decode('utf-8', errors='replace')}")

    def check_runtime(self, module_lib):
        values = (c.c_int * 4)()
        cudart, blas = c.c_char_p(), c.c_char_p()
        self.checked(self._runtime(values, c.byref(cudart), c.byref(blas)))
        paths = {"libcudart.so.12": Path(cudart.value.decode()).resolve(strict=True),
                 "libcublasLt.so.12": Path(blas.value.decode()).resolve(strict=True)}
        equivalent = {}
        for name, path in paths.items():
            pinned = (module_lib / name).resolve(strict=True)
            same_inode = path.samefile(pinned)
            path_sha = digest(path)
            need(same_inode or path_sha == digest(pinned),
                 "Resolved CUDA runtime or cuBLASLt differs in bytes from the CUDA 12.8.1 module")
            equivalent[name] = {"same_inode_as_module": same_inode, "sha256": path_sha}
        return {**dict(zip(("cuda_runtime", "cuda_driver", "cublaslt_version", "cublaslt_cudart"),
                           values, strict=True)), "resolved_module_library_basenames": {k: v.name for k, v in paths.items()},
                "module_library_byte_identity": equivalent}

    def create(self, stream):
        counts, stream_id = (c.c_int * 5)(), c.c_ulonglong()
        self.checked(self._create(stream.cuda_stream, c.byref(self.handle), counts, c.byref(stream_id)))
        need(self.handle.value and counts[4] and stream_id.value, "Missing bound algorithm or nondefault stream ID")
        return {"fingerprint": "ed5b2ec2cd3aa63e", "descriptor_bytes": 64, "algo_check_workspace_bytes": [0, 0],
                "both_algo_checks_passed": True, "checked_stream_device": 0, "stream_id": stream_id.value,
                "returned": dict(zip(("m160_top24", "m256_top24", "m160_top1", "m256_top1"),
                                     counts[:4], strict=True)), "descriptor_found_in_query_bitmask": counts[4]}

    def bind(self, lane, tensors):
        self.checked(self._bind(self.handle, lane, *(x.data_ptr() for x in tensors)))

    def launch(self, lane):
        self.checked(self._launch(self.handle, lane))

    def unbind(self):
        self.checked(self._unbind(self.handle))

    def confirm(self):
        self.checked(self._confirm(self.handle))

    def close(self):
        if self.handle.value:
            self._close(self.handle)


def gpu_storage(torch, tensor, shape, dtype):
    need(tensor.device == torch.device("cuda", 0) and tensor.dtype == dtype and tuple(tensor.shape) == shape,
         "Unexpected CUDA device, precision or projection shape")
    need(tensor.is_contiguous() and tensor.storage_offset() == 0 and tensor.data_ptr() % 256 == 0 and
         tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size(),
         "Unexpected projection pointer alignment or tensor storage span")
    return {"device_index": tensor.device.index, "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "byte_span": tensor.numel() * tensor.element_size(), "data_ptr_mod_256": tensor.data_ptr() % 256,
            "storage_offset": tensor.storage_offset()}


def stock_library_paths():
    # On the HPG Linux host, preserve the original Torch module's loaded dependencies.
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            path = Path(fields[5])
            if path.name.startswith(("libcublas.so.", "libcublasLt.so.", "libcudart.so.")):
                paths.add(path.resolve(strict=True))
    return paths


def synchronized(stream, fn):
    stream.synchronize()
    started = monotonic()
    result = fn()
    stream.synchronize()
    return result, (monotonic() - started) * 1e6


def current_stream(torch, stream):
    need(torch.cuda.current_stream().cuda_stream == stream.cuda_stream, "Stock and bridge stream ownership changed")


def allocate(torch):
    workspace = torch.zeros(WORKSPACE, dtype=torch.uint8, device="cuda")
    buffers = {m: (torch.zeros((m, N), dtype=torch.bfloat16, device="cuda"),
                   torch.empty((m, N), dtype=torch.bfloat16, device="cuda")) for m in (160, 256)}
    return workspace, buffers


def bound(torch, bridge, lane, a, b, cbuf, d, workspace):
    m = ROWS[LAYOUTS[lane]]
    tensors = (a, b, cbuf, d, workspace)
    details = [gpu_storage(torch, t, shape, dtype) for t, shape, dtype in zip(
        tensors, ((m, K), (N, K), (m, N), (m, N), (WORKSPACE,)),
        (torch.bfloat16,) * 4 + (torch.uint8,), strict=True)]
    bridge.bind(lane, tensors)
    return dict(zip(("input", "packed_qkv", "c", "output", "workspace"), details, strict=True))


def gpu_smoke(torch, stream, bridge, work, buffers):
    # Only six deliberately placed, independently calculated nonzero outputs and the remaining entries zero.
    w = torch.zeros((N, K), device="cuda", dtype=torch.bfloat16)
    wc = (0, 4096, 6143)
    for field, weights in zip(wc, ((1, -2), (3, 4), (-1, 6)), strict=True):
        w[field, 0], w[field, 4095] = weights
    corner_inputs = ((2, 5), (7, -3))
    corner_outputs = ((-8, 26, 28), (13, 9, -25))
    first = {}
    for lane in (2, 3):
        m = ROWS[LAYOUTS[lane]]
        cbuf, out = buffers[m]
        a = torch.zeros((m, K), device="cuda", dtype=torch.bfloat16)
        at = (2, 157)
        for row, tokens in zip(at, corner_inputs, strict=True):
            a[row, 0], a[row, 4095] = tokens
        try:
            bound(torch, bridge, lane, a, w, cbuf, out, work)
            out.fill_(float("nan"))
            _, first[str(m)] = synchronized(stream, lambda: bridge.launch(lane))
            want = torch.zeros_like(out)
            for row, numbers in zip(at, corner_outputs, strict=True):
                for column, value in zip(wc, numbers, strict=True):
                    want[row, column] = value
            need(torch.equal(out, want), "Independent CUDA scalar Q/K/V data/stride witness failed")
        finally:
            bridge.unbind()
    return {"passed": True, "row_counts": [160, 256], "full_coordinates_checked": (160 + 256) * N,
            "nonzero_coordinates_per_width": 6, "cold_synthetic_first_dispatch_us_by_m": first}


def report_times(samples):
    return {"median": median(samples), "min": min(samples), "max": max(samples), "samples": samples}


def warm_clock(torch, stream, operations):
    names = tuple(operations)
    need(len(names) == 8 and BLOCKS == 2 * len(names), "Changed timing schedule")
    for fn in operations.values():
        for _ in range(3):
            fn()
    stream.synchronize()
    samples = {k: [] for k in names}
    for block in range(BLOCKS):
        current_stream(torch, stream)
        order = names if block < len(names) else names[::-1]
        offset = block % len(names)
        order = order[offset:] + order[:offset]
        intervals = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                     for name in order}
        for name in order:
            begin, end = intervals[name]
            fn = operations[name]
            begin.record(stream)
            for _ in range(CALLS):
                fn()
            end.record(stream)
        stream.synchronize()
        for name, (begin, end) in intervals.items():
            value = 1000 * begin.elapsed_time(end) / CALLS
            need(0 < value < 100000, "Invalid CUDA event duration")
            samples[name].append(value)
    return {"event_us_per_call": {name: report_times(v) for name, v in samples.items()},
            "paired_fused_over_stock": {
                layout: report_times([a / b for a, b in zip(samples["fused/" + layout],
                                                           samples["stock/" + layout], strict=True)])
                for layout in LAYOUTS}, "blocks": BLOCKS, "calls_per_block": CALLS}


def check_carrier(torch, layouts, input_norm_match, hook_checks):
    need(tuple(hook_checks) == ("native64", "compact40_actual") and
         all(set(checks) == {"input_norm_raw_exact", *(op + "_raw_exact" for op in OPS)} and all(checks.values())
             for checks in hook_checks.values()),
         "Original Torch hook parity failed for generated native or compact original path")
    need(input_norm_match["changed_raw_bits"] == 0, "Generated native/compact model RMSNorm input bits changed")
    reference = selected(*layouts["native64"])
    for layout in LAYOUTS:
        x, identities = layouts[layout]
        shape = (4, ROWS[layout] // 4, K)
        gpu_storage(torch, x, shape, torch.bfloat16)
        need(identities.ndim == 1 and identities.numel() and
             bool((identities[1:] > identities[:-1]).all()) and
             bool(0 <= identities[0] and identities[-1] < ROWS[layout]) and
             bool(torch.isfinite(x).all()) and raw(torch, selected(x, identities), reference),
             f"Retained source rows or finite normalized values changed in {layout}")
    short, ia = layouts["compact40_scatter"]
    pad, ib = layouts["wide64_prefix"]
    need(torch.equal(ia, ib) and raw(torch, view_rows(short), view_rows(pad)[:160]) and
         not bool(view_rows(pad)[160:].any()), "Fixed-flat-row width control failed")


def case(torch, stream, bridge, model, compact, rows, mode, pad, modules, packed, workspace, buffers):
    (layouts, norm_stats, hooks, _), carrier_us = synchronized(
        stream, lambda: matrices(torch, model, compact, rows, mode, pad, "cuda", True))
    check_carrier(torch, layouts, norm_stats, hooks)
    stock, fused, repeats, first, pointers, operations, indexes = {}, {}, {}, {}, {}, {}, {}
    try:
        start = monotonic()
        for lane, name in enumerate(LAYOUTS):
            x, idx = layouts[name]
            indexes[name] = idx.cpu()
            cbuf, d = buffers[ROWS[name]]
            pointers[name] = bound(torch, bridge, lane, view_rows(x), packed, cbuf, d, workspace)
            operations["stock/" + name] = lambda a=x: tuple(op(a) for op in modules)
            operations["fused/" + name] = lambda i=lane: bridge.launch(i)
        bind_us = (monotonic() - start) * 1e6
        current_stream(torch, stream)
        for name in LAYOUTS:
            expect = ROWS[name]
            _, d = buffers[expect]
            calls = {route: operations[route + "/" + name] for route in ("stock", "fused")}
            first[name], repeats[name] = {}, {}
            for route, fn in calls.items():
                captures = []
                for repeat in range(REPEATS):
                    if route == "fused":
                        d.fill_(float("nan"))
                    result, host_us = synchronized(stream, fn)
                    if repeat == 0:
                        first[name][route] = host_us
                    out = (tuple(view_rows(t).detach().cpu() for t in result) if route == "stock"
                           else unpack(d.cpu()))
                    need(all(t.shape == (expect, width) and t.dtype == torch.bfloat16 and
                             bool(torch.isfinite(t).all()) for t, width in zip(out, PARTS, strict=True)),
                         "Nonfinite, missing poison overwrite or unexpected BF16 projection result")
                    captures.append(out)
                repeats[name][route] = {op: all(raw(torch, captures[0][part], item[part]) for item in captures[1:])
                                       for part, op in enumerate(OPS)}
                (stock if route == "stock" else fused)[name] = captures[0]
        fidelity = compare_paths(torch, fused, stock, indexes)
        times = warm_clock(torch, stream, operations)
        bridge.confirm()
    finally:
        bridge.unbind()
    return {"carrier_and_hook_canary_host_us": carrier_us, "bind_and_pointer_validation_host_us": bind_us,
            "original_hooks_raw_exact": hooks, "native_actual_norm_stats": norm_stats,
            "pointer_stride_records": pointers, "compared_retained_rows": {k: len(v) for k, v in indexes.items()},
            "same_layout_repeated_exact": repeats, "first_case_dispatch_synchronized_host_us": first,
            "fidelity": fidelity, "timing": times}


def decisions(cases):
    truth = {"fused_width_only_all_and_retained_exact": True, "fused_native_actual_retained_exact": True,
             "fused_vs_stock_all_physical_exact": True, "fused_vs_stock_retained_exact": True,
             "both_routes_repeat_exact": True}
    for case_result in cases.values():
        fidelity = case_result["fidelity"]
        truth["fused_width_only_all_and_retained_exact"] &= (
            is_exact(fidelity["fused"]["width_only_all_first_160"]) and is_exact(fidelity["fused"]["width_only_retained"]))
        truth["fused_native_actual_retained_exact"] &= is_exact(fidelity["fused"]["native_actual_retained"])
        truth["fused_vs_stock_all_physical_exact"] &= all(is_exact(row["all_physical"])
                                                         for row in fidelity["fused_vs_stock"].values())
        truth["fused_vs_stock_retained_exact"] &= all(is_exact(row["retained"])
                                                     for row in fidelity["fused_vs_stock"].values())
        truth["both_routes_repeat_exact"] &= all(all(parts.values())
                                                 for layout in case_result["same_layout_repeated_exact"].values()
                                                 for parts in layout.values())
    return {**truth, "joint_exact_generated_layer0_projection": all(truth.values()),
            "kernel_identity_tested": False, "whole_reader_equivalence_tested": False}


def main(args):
    import torch

    torch.set_num_threads(1)
    start = monotonic()
    cfg = plan()
    _, meta, pins = setup_inputs(cfg)
    expected = read(HERE / "E218_N6144_REFERENCE.json")
    need(digest(HERE / "E218_N6144_REFERENCE.json") == E218_REF_SHA and
         expected["selected"]["descriptor_fingerprint_fnv64"] == "ed5b2ec2cd3aa63e" and
         cfg["checkpoints"][0] == list(ASSIGNMENT) and tuple(RESTRICTED) == ("local", "keep_a", "keep_b") and
         tuple(torch.cuda.get_device_capability()) == (12, 0) and torch.version.cuda == "12.8",
         "E218 reference, E192 assignment, support views, or GPU capability changed")
    env = runtime(torch, args.model_root, cfg, meta)
    torch.backends.cuda.matmul.allow_tf32 = False
    reduction_flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.cuda.reset_peak_memory_stats()
    stream = torch.cuda.Stream(device=0)
    before = stock_library_paths()
    need(len(before) == 3 and all(any(p.name.startswith(name) for p in before)
                                  for name in ("libcublas.so.", "libcublasLt.so.", "libcudart.so.")),
         "Stock PyTorch CUDA libraries were not uniquely mapped before loading the CUDA bridge")
    bridge, library = synchronized(stream, lambda: Bridge(args.library))
    need(stock_library_paths() == before, "Bridge changed stock Torch's mapped CUDA libraries")
    library_receipt, runtime_us = synchronized(stream, lambda: bridge.check_runtime(args.cuda_module_lib))
    rows = full_fixture_rows(SEED)
    generated_pin = sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    geometry_receipt = {"seed": SEED, "generated_tokens_sha256": generated_pin, "rows": len(rows), "context_lengths": [len(r["context"]) for r in rows],
                        "target_lengths": [len(r["target"]) for r in rows], "native_width": 64, "compact_width": 40}
    need(generated_pin == GENERATED_TOKENS_SHA and geometry_receipt["context_lengths"] == [52, 59, 45, 48] and
         geometry_receipt["target_lengths"] == [1, 3, 4, 2], "Inherited generated token shape changed")
    write(args.work / "runtime-admission.json", {"runtime": env, "module": library_receipt,
                                                "generated_geometry": geometry_receipt,
                                                "stock_maps_unchanged_by_bridge": True}, sync=True)
    with torch.cuda.stream(stream), torch.inference_mode():
        current_stream(torch, stream)
        descriptor, setup = synchronized(stream, lambda: bridge.create(stream))
        phase, alloc_us = synchronized(stream, lambda: allocate(torch))
        workspace, buffers = phase
        try:
            gpu_check, smoke_us = synchronized(stream, lambda: gpu_smoke(torch, stream, bridge, workspace, buffers))
            write(args.work / "descriptor-admission.json", {"descriptor": descriptor, "gpu_smoke": gpu_check}, sync=True)
            (model, compact, pad, model_report), model_load_us = synchronized(
                stream, lambda: loaders(args, cfg, pins, ASSIGNMENT))
            try:
                modules = tuple(getattr(model.model.model.layers[0].self_attn, name) for name in OPS)
                need(all(type(m) is torch.nn.Linear and m.bias is None and not m.training
                         for m in modules), "Stock Q/K/V modules are not untouched bias-free PyTorch Linear")
                for module, width in zip(modules, PARTS, strict=True):
                    gpu_storage(torch, module.weight, (width, K), torch.bfloat16)
                with model.precision():
                    packed, pack_us = synchronized(stream, lambda: pack(torch, tuple(m.weight for m in modules)))
                    need(all(raw(torch, a, m.weight) and bool(torch.isfinite(a).all())
                             for a, m in zip(packed.split(PARTS, dim=0), modules, strict=True)),
                         "Weight packing changed raw BF16 rows or admitted nonfinite parameters")
                    outcomes = {mode: case(torch, stream, bridge, model, compact, rows, mode, pad, modules,
                                           packed, workspace, buffers) for mode in RESTRICTED}
                verdict = decisions(outcomes)
                memory = peaks(torch)
                elapsed = monotonic() - start
                need(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == reduction_flag and
                     elapsed < 460 and max(memory.values()) <= 80 * 2**30,
                     "Original stock policy, application time or peak allocation cap changed")
            finally:
                model.stack.close()
        finally:
            stream.synchronize()
            bridge.close()
    value = {"study": STUDY, "status": "generated-only-complete", "native_inputs": 0, "checkpoints": 1,
             "source_generated_geometry": geometry_receipt, "model": cfg["model"]["id"],
             "model_revision": cfg["model"]["revision"], "model_manifest_sha256": cfg["model"]["historical_model_sha256"],
             "e218_reference_sha256": E218_REF_SHA, "protocol_sha256": digest(HERE / "PROTOCOL.md"),
             "input_manifest_sha256": args.manifest_sha256, "bridge_sha256": digest(args.library),
             "runtime": env, "vendor_runtime": library_receipt, "frozen_descriptor": descriptor,
             "gpu_smoke": gpu_check, "stock_bf16_reduced_precision_reduction": reduction_flag, "allow_tf32": False,
             "stream_same_for_both_routes": True, "stock_maps_unchanged_by_bridge": True, "shape": {"m": [160, 256], "k": K, "n": N, "parts": list(PARTS)},
             "workspace_bytes": WORKSPACE, "fused_c_and_d_buffer_bytes": 2 * (160 + 256) * N * 2,
             "packed_bytes": N * K * 2, "repeat_calls": REPEATS, "verdict": verdict, "by_generated_view": outcomes,
             "one_time_synchronized_host_us": {"library_load": library, "runtime_library_identity": runtime_us,
                  "weight_cat": pack_us, "buffer_and_workspace_allocation_and_zero": alloc_us,
                  "descriptor_create_fingerprint_and_algo_check": setup, "pre_model_gpu_fixture": smoke_us,
                  "checkpoint_load": model_load_us, "original_loader_report": model_report},
             "peak_pytorch_allocator": memory, "elapsed_seconds": elapsed}
    print(write(args.work / "terminal.json", value, sync=True), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for flag in ("model-root", "library", "cuda-module-lib", "work"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    main(parser.parse_args())

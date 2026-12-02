"""Independently reconcile the E230 content-free aggregate and status gates."""
from argparse import ArgumentParser
from hashlib import sha256
from math import isclose, isfinite
import json
from pathlib import Path
from statistics import median

from geometry_e230 import LAYOUTS, ROWS, OPS, PARTS, N, K, WORKSPACE, need

VIEWS = ("local", "keep_a", "keep_b")
REFERENCE_SHA = "9116f95e770ca347348ad3128c1acf966d09d4b5b27481835b9be593d3d6c488"
HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_stat(op_stats, rows):
    need(set(op_stats) == set(OPS), "Missing projection part")
    for op, w in zip(OPS, PARTS, strict=True):
        d = op_stats[op]
        total, raw = d["coordinates"], d["changed_raw_coordinates"]
        changed_rows, numeric = d["changed_raw_rows"], d["changed_numeric_coordinates"]
        need(d["columns"] == w and d["rows"] == rows and rows > 0 and total == rows*w and
             0 <= numeric <= raw <= total and 0 <= changed_rows <= rows and changed_rows <= raw <= changed_rows*w and
             isfinite(d["mean_abs"]) and 0 <= d["mean_abs"] <= d["max_abs"] and isfinite(d["max_abs"]) and
             (d["max_abs"] == 0) == (numeric == 0), "Inconsistent numeric comparison")
    return not any(x["changed_raw_coordinates"] for x in op_stats.values())


def series(item, values=None):
    z = item["samples"]
    need(len(z) == 16 and all(isfinite(x) and x > 0 for x in z) and
         z and item["min"] == min(z) and item["max"] == max(z) and item["median"] == median(z),
         "Inconsistent sample timing")
    if values is not None:
        need(all(isclose(a, b, rel_tol=1e-14) for a, b in zip(z, values, strict=True)), "Wrong paired timing ratio")
    return z


def check_case(rc):
    counts = rc["compared_retained_rows"]
    need(set(counts) == set(LAYOUTS) and len(set(counts.values())) == 1, "Different retained row denominators")
    retained = counts["native64"]
    need(type(retained) is int and 0 < retained < 160, "Invalid retained row count")
    layout_pointers = rc["pointer_stride_records"]
    need(set(layout_pointers) == set(LAYOUTS), "Unexpected pointer roles")
    for layout, ptr in layout_pointers.items():
        m = ROWS[layout]
        records = (("input", (m, K), (K, 1), m*K*2),
                   ("packed_qkv", (N, K), (K, 1), N*K*2),
                   ("c", (m, N), (N, 1), m*N*2),
                   ("output", (m, N), (N, 1), m*N*2),
                   ("workspace", (WORKSPACE,), (1,), WORKSPACE))
        need(set(ptr) == {x[0] for x in records}, "Invalid pointer roles")
        for key, shape, stride, nbytes in records:
            x = ptr[key]
            need(x == {"shape": list(shape), "stride": list(stride), "byte_span": nbytes,
                       "device_index": 0, "data_ptr_mod_256": 0, "storage_offset": 0}, "Invalid CUDA span")
    repeats = rc["same_layout_repeated_exact"]
    seen = []
    need(set(repeats) == set(LAYOUTS), "Missing repeat layouts")
    for by_route in repeats.values():
        need(set(by_route) == {"stock", "fused"}, "Missing repeat route")
        for d in by_route.values():
            need(set(d) == set(OPS) and all(type(v) is bool for v in d.values()), "Missing or invalid projection repeat")
            seen.extend(d.values())
    checks = {}
    fidelity = rc["fidelity"]
    for geometry in ("fused", "stock"):
        rows = fidelity[geometry]
        need(set(rows) == {"width_only_all_first_160", "width_only_retained", "native_actual_retained"},
             "Missing width comparison")
        checks[geometry] = {k: check_stat(v, 160 if k == "width_only_all_first_160" else retained)
                            for k, v in rows.items()}
    need(set(fidelity["fused_vs_stock"]) == set(LAYOUTS), "Missing stock reference")
    stock_all, stock_retained = [], []
    for layout, d in fidelity["fused_vs_stock"].items():
        need(set(d) == {"all_physical", "retained"}, "Missing strict stock reference")
        stock_all.append(check_stat(d["all_physical"], ROWS[layout]))
        stock_retained.append(check_stat(d["retained"], retained))
    result = (checks["fused"]["width_only_all_first_160"] and checks["fused"]["width_only_retained"],
              checks["fused"]["native_actual_retained"], all(stock_all), all(stock_retained), all(seen))
    t = rc["timing"]
    need(t["blocks"] == 16 and t["calls_per_block"] == 16 and
         set(t["event_us_per_call"]) == {route + "/" + layout for layout in LAYOUTS for route in ("stock", "fused")} and
         set(t["paired_fused_over_stock"]) == set(LAYOUTS), "Wrong set of timing routes or sampling budget")
    timing = {}
    for layout in LAYOUTS:
        a, b = (series(t["event_us_per_call"][r + "/" + layout]) for r in ("fused", "stock"))
        ratios = t["paired_fused_over_stock"][layout]
        series(ratios, [x/y for x, y in zip(a, b, strict=True)])
        timing[layout] = {"fused_event_us_median": median(a), "stock_triplet_event_us_median": median(b),
                          "paired_fused_over_stock_median": ratios["median"]}
    return result, timing


def analyze(z, pin):
    need(z["study"] == "E230" and z["status"] == "generated-only-complete" and z["native_inputs"] == 0 and
         z["checkpoints"] == 1 and z["model"] == "meta-llama/Meta-Llama-3-8B-Instruct" and
         z["model_revision"] == "uf-hpg-2024-04-19" and
         z["protocol_sha256"] == digest(HERE / "PROTOCOL.md") and z["input_manifest_sha256"] == pin and
         z["e218_reference_sha256"] == REFERENCE_SHA and z["shape"] == {"m": [160, 256], "k": K, "n": N, "parts": list(PARTS)} and
         z["workspace_bytes"] == WORKSPACE and z["repeat_calls"] == 3 and
         z["stock_maps_unchanged_by_bridge"] is True and z["stream_same_for_both_routes"] is True,
         "Changed checkpoint, source, shape or stream scope")
    fixture = z["source_generated_geometry"]
    need(fixture == {"seed": 188123, "rows": 4, "context_lengths": [52, 59, 45, 48], "target_lengths": [1, 3, 4, 2],
                     "native_width": 64, "compact_width": 40,
                     "generated_tokens_sha256": "4f80167ec50002ee8bd2668a06e06655d50da11a52f39255657b8503855820b0"},
         "Generated token source changed")
    cold = z["gpu_smoke"]["cold_synthetic_first_dispatch_us_by_m"]
    need(set(cold) == {"160", "256"} and all(isfinite(v) and v > 0 for v in cold.values()),
         "Missing cold first-dispatch timings")
    need(z["frozen_descriptor"]["fingerprint"] == "ed5b2ec2cd3aa63e" and z["frozen_descriptor"]["descriptor_bytes"] == 64 and
         z["frozen_descriptor"]["both_algo_checks_passed"] is True and
         z["frozen_descriptor"]["algo_check_workspace_bytes"] == [0, 0] and
         z["gpu_smoke"]["passed"] is True and z["gpu_smoke"]["full_coordinates_checked"] == (160 + 256) * N,
         "Changed descriptor or missing independent CUDA witness")
    need(set(z["by_generated_view"]) == set(VIEWS), "Incomplete generated views")
    by_view = {v: check_case(z["by_generated_view"][v]) for v in VIEWS}
    decisions = dict(zip(
        ("fused_width_only_all_and_retained_exact", "fused_native_actual_retained_exact",
         "fused_vs_stock_all_physical_exact", "fused_vs_stock_retained_exact", "both_routes_repeat_exact"),
        (all(x) for x in zip(*(v[0] for v in by_view.values()), strict=True)), strict=True))
    decisions.update(joint_exact_generated_layer0_projection=all(decisions.values()),
                     kernel_identity_tested=False, whole_reader_equivalence_tested=False)
    need(decisions == z["verdict"] and max(z["peak_pytorch_allocator"].values()) <= 80*2**30 and
         z["elapsed_seconds"] < 460, "Decision or bound mismatch")
    return {"study": "E230", "content_free": True, "native_inputs": 0, "stock_and_fused_gates": decisions,
            "timings": {k: t for k, (_, t) in by_view.items()}, "one_time_synchronized_host_us": z["one_time_synchronized_host_us"],
            "peak_pytorch_allocator": z["peak_pytorch_allocator"], "protocol_sha256": z["protocol_sha256"],
            "model_manifest_sha256": z["model_manifest_sha256"], "input_manifest_sha256": pin}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--summary", type=Path, required=True)
    args = p.parse_args()
    terminal = args.run / "terminal.json"
    z = json.loads(terminal.read_bytes())
    summary = analyze(z, args.manifest_sha256)
    need(digest(args.run / "projection_bridge.so") == z["bridge_sha256"], "Run binary changed")
    summary["terminal_sha256"] = digest(terminal)
    with args.summary.open("x") as f:
        json.dump(summary, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")

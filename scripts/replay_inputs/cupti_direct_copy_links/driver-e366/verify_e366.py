"""Exact generated CUPTI scope attribution, with no timing-based joins."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import os
import re

from verify_e342 import BYTES, COMMON_SCHEMA, TRACE_SCHEMA, Stop, api_rows, fingerprint, ints, only, require, verify_common


STUDY = "kam-e366-cupti-direct-driver-copy-scope-v1"
DRIVER_D2D_NAMES = {"cuMemcpyDtoDAsync", "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync_ptsz", "cuMemcpyDtoDAsync_v2_ptsz"}
DRIVER_NAMES = DRIVER_D2D_NAMES | {"cuMemcpyAsync", "cuMemcpyAsync_ptsz"}
RUNTIME_NAMES = {"cudaMemcpyAsync", "cudaMemcpyAsync_v3020", "cudaMemcpyAsync_ptsz", "cudaMemcpyAsync_ptsz_v7000"}
LAUNCH_NAMES = {"cudaGraphLaunch", "cudaGraphLaunch_v10000", "cudaGraphLaunch_ptsz", "cudaGraphLaunch_ptsz_v10000"}
LAUNCH_OPS = frozenset(range(3, 25, 3))
COPY_OPS = frozenset(range(1, 25)) - LAUNCH_OPS
SCHEMA = COMMON_SCHEMA | TRACE_SCHEMA | {"lane": 1, "venue": 2, "callback": 8}


def read(path, lane):
    with path.open("rb") as stream:
        data = stream.read(524289)
    require(0 < len(data) <= 524288, "wire-cap")
    return decode(data, lane)


def decode(data, lane):
    require(data.endswith(b"\n") and b"\r" not in data, "wire-framing")
    lines = data.decode("ascii").splitlines()
    require(10 <= len(lines) <= 4096, "wire-line-count")
    rows = defaultdict(list)
    for line in lines:
        label, *fields = line.split("\t")
        require(label in SCHEMA and len(fields) == SCHEMA[label], "wire-record-or-arity")
        rows[label].append(tuple(fields))
    require(only(rows, "lane") == (lane,), "incorrect-lane")
    return rows


def callbacks(rows, lane):
    entries = {"runtime": api_rows(rows, "runtime"), "driver": api_rows(rows, "driver")}
    scopes = {}
    for op, corr in map(ints, rows["external"]):
        require(1 <= op <= 24 and corr not in scopes and corr in entries["runtime"].keys() | entries["driver"].keys(),
                "unbound-or-duplicate-external-scope")
        scopes[corr] = op

    phases = defaultdict(dict)
    observed_scoped_callbacks = defaultdict(set)
    for domain, op, code, corr, side, context_equal, status, name in rows["callback"]:
        op, code, corr, side, context_equal, status = ints((op, code, corr, side, context_equal, status))
        require((domain == "driver" and op in COPY_OPS and name in DRIVER_NAMES)
                or (domain == "runtime" and ((op in COPY_OPS and name in RUNTIME_NAMES)
                    or (op in LAUNCH_OPS and name in LAUNCH_NAMES))), "callback-kind-or-scope")
        require(side in {0, 1} and side not in phases[domain, corr], "duplicate-callback-site")
        observed_scoped_callbacks[domain, op].add(corr)
        phases[domain, corr][side] = (op, code, context_equal, status, name)

    indexed = defaultdict(list)
    for (domain, corr), calls in phases.items():
        if set(calls) != {0, 1} or calls[0] != calls[1]:
            continue
        op, code, context_equal, status, name = calls[0]
        if lane == "driver" and domain == "driver" and name not in DRIVER_D2D_NAMES:
            continue
        if context_equal != 1 or status != 0 or scopes.get(corr) != op:
            continue
        matching = entries[domain].get(corr)
        if matching is not None and matching[0] == code and 0 < matching[1] <= matching[2] and matching[3] == 0:
            indexed[domain, op].append(corr)
    exact = {key: values[0] for key, values in indexed.items()
             if len(values) == 1 and len(observed_scoped_callbacks[key]) == 1}

    def linked_activity(domain, corr):
        op, activity = scopes.get(corr), entries[domain].get(corr)
        if op is not None and activity is not None and 0 < activity[1] <= activity[2] and activity[3] == 0:
            return op
        return None

    return scopes, exact, linked_activity, phases


def graph_activity(rows, context, stream, typed_ids, exact, linked_activity):
    source, executable, node_a, node_b = typed_ids
    launches = {op: exact.get(("runtime", op)) for op in LAUNCH_OPS}
    pair = defaultdict(list)
    rows_complete = len(rows["kernel"]) == 16
    every_kernel_venue = True
    every_kernel_stream = True
    all_executable_ids = True
    all_source_ids = True
    for row in rows["kernel"]:
        corr, graph, node, start, end, gx, gy, gz, bx, by, bz, activity_context, activity_stream = ints(row[:-1])
        runtime_op = linked_activity("runtime", corr)
        driver_op = linked_activity("driver", corr)
        if (runtime_op is not None and driver_op is not None and runtime_op != driver_op):
            rows_complete = False
            continue
        op = runtime_op if runtime_op is not None else driver_op
        direct = op in LAUNCH_OPS and launches[op] is not None
        direct &= driver_op is not None or (runtime_op is not None and launches.get(runtime_op) == corr)
        if not direct or node <= 0 or row[-1] != "e323_same_symbol" or not 0 < start < end:
            rows_complete = False
            continue
        pair[op].append((node, start, end, (gx, gy, gz, bx, by, bz)))
        every_kernel_venue &= activity_context == context
        every_kernel_stream &= activity_stream == stream
        all_executable_ids &= graph == executable
        all_source_ids &= node in (node_a, node_b)

    windows = {}
    node_sets = set()
    for op, observed in pair.items():
        time_order = sorted(observed, key=lambda row: row[1])
        if len(time_order) != 2:
            rows_complete = False
            continue
        early, late = time_order
        layout = {early[3], late[3]}
        if early[0] == late[0] or early[2] > late[1] or layout != {(24, 1, 1, 128, 1, 1), (1, 1, 1, 128, 1, 1)}:
            rows_complete = False
            continue
        windows[op] = (early[1], late[2])
        node_sets.add(tuple(sorted((early[0], late[0]))))
    exact_graph = rows_complete and set(windows) == LAUNCH_OPS and len(node_sets) == 1 and every_kernel_venue
    return windows, {
        "launch_callbacks_linked": sum(value is not None for value in launches.values()),
        "exact_kernel_launch_pairs": len(windows),
        "all_exact_graph_launch_windows": exact_graph,
        "source_and_executable_ids_distinct": source != executable,
        "all_graph_activity_executable_ids": exact_graph and all_executable_ids,
        "all_graph_activity_original_source_node_ids": exact_graph and all_source_ids,
        "all_graph_kernel_context_ids_match": exact_graph and every_kernel_venue,
        "all_graph_kernel_stream_ids_equal_user_stream": exact_graph and every_kernel_stream,
    }


def copy_activity(rows, context, stream, scopes, exact, graph_windows):
    d2d = []
    other_scopes_ok = True
    for row in rows["copy"]:
        fields = ints(row[:-1])
        require(row[-1] in {"d2d", "other"}, "copy-kind")
        corr, runtime_corr, graph, node, *_ = fields
        if row[-1] == "d2d":
            d2d.append(fields)
        else:
            other_scopes_ok &= graph == node == 0 and corr not in scopes and runtime_corr not in scopes

    valid_structure = len(d2d) == 16 and other_scopes_ok
    valid_sizes = Counter(row[6] for row in d2d) == {BYTES[0]: 8, BYTES[1]: 8}
    valid_stream_context = len(d2d) == 16 and all(row[8] == context and row[9] == stream for row in d2d)
    driver_scope = {corr: op for (domain, op), corr in exact.items() if domain == "driver" and op in COPY_OPS}
    runtime_scope = {corr: op for (domain, op), corr in exact.items() if domain == "runtime" and op in COPY_OPS}
    driver_links = runtime_links = runtime_zero = 0
    windows = {}
    crossed = duplicates = invalid_scoped_sizes = 0
    for corr, runtime_corr, graph, node, start, end, size, count, _, _ in d2d:
        valid_structure &= graph == node == 0 and count == 1 and 0 < start < end
        driver = driver_scope.get(corr)
        runtime = runtime_scope.get(runtime_corr)
        driver_links += driver is not None
        runtime_links += runtime is not None
        runtime_zero += runtime_corr == 0
        if driver is not None and runtime is not None and driver != runtime:
            crossed += 1
            continue
        op = driver if driver is not None else runtime
        if op is None:
            continue
        if size != BYTES[(op - 1) % 3]:
            invalid_scoped_sizes += 1
            continue
        if op in windows:
            duplicates += 1
            continue
        windows[op] = (start, end)
    exact_copy_scope = (valid_structure and valid_sizes and valid_stream_context and set(windows) == COPY_OPS
                        and crossed == duplicates == invalid_scoped_sizes == 0)

    exact_order = None
    if exact_copy_scope and set(graph_windows) == LAUNCH_OPS:
        exact_order = True
        previous = 0
        for op in sorted(LAUNCH_OPS):
            x0, x1 = windows[op - 2]
            y0, y1 = windows[op - 1]
            g0, g1 = graph_windows[op]
            exact_order &= previous <= x0 < x1 <= y0 < y1 <= g0 < g1
            previous = g1

    return {
        "device_d2d_records": len(d2d),
        "D2D_sizes_and_counts_exact": valid_structure and valid_sizes,
        "all_D2D_stream_and_context_match_typed_getters": valid_stream_context,
        "exact_driver_callback_API_device_links": driver_links,
        "exact_runtime_callback_API_device_links": runtime_links,
        "device_runtime_corr_zero_count": runtime_zero,
        "device_scope_noncrossed_and_exact": exact_copy_scope,
        "physical_staging_order_after_identity": exact_order,
        "copy_link_crosses_scope_count": crossed,
        "copy_duplicate_scope_count": duplicates,
        "copy_wrong_size_for_scope_count": invalid_scoped_sizes,
    }


def grade(rows, lane):
    verify_common(rows, True, fingerprint())
    context, stream = ints(only(rows, "venue"))
    typed = ints(only(rows, "ids"))
    require(all(typed) and typed[2] != typed[3], "typed-source-identities")
    lost, error, buffers = ints(only(rows, "loss"))
    require(lost == error == 0 and buffers > 0, "cupti-drop-or-callback-error")
    scopes, exact, linked_activity, phases = callbacks(rows, lane)
    windows, graph = graph_activity(rows, context, stream, typed, exact, linked_activity)
    copies = copy_activity(rows, context, stream, scopes, exact, windows)
    selected_driver = sum(("driver", op) in exact for op in COPY_OPS)
    selected_runtime = sum(("runtime", op) in exact for op in COPY_OPS)
    observed_runtime_copy_callbacks = [
        sides for (domain, _), sides in phases.items()
        if domain == "runtime" and any(value[0] in COPY_OPS for value in sides.values())
    ]
    return graph | copies | {
        "independent_endpoint_exact": True,
        "no_lost_activity_or_callback_errors": True,
        "driver_copy_callback_API_scopes": selected_driver,
        "runtime_copy_callback_API_scopes": selected_runtime,
        "runtime_copy_callback_enter_count": sum(0 in sides for sides in observed_runtime_copy_callbacks),
        "runtime_copy_callback_observed_count": len(observed_runtime_copy_callbacks),
        "copy_api_lane": lane,
    }


def contrast(runtime_rows, driver_rows):
    runtime = grade(runtime_rows, "runtime")
    driver = grade(driver_rows, "driver")

    def required_venue(lane):
        return (lane["all_exact_graph_launch_windows"] and lane["all_graph_activity_executable_ids"]
                and lane["source_and_executable_ids_distinct"] and lane["D2D_sizes_and_counts_exact"]
                and lane["all_D2D_stream_and_context_match_typed_getters"])

    runtime_admitted = required_venue(runtime) and runtime["runtime_copy_callback_API_scopes"] == 16
    driver_pass = (required_venue(driver) and driver["driver_copy_callback_API_scopes"] == 16
                   and driver["runtime_copy_callback_observed_count"] == 0 and driver["device_runtime_corr_zero_count"] == 16
                   and driver["exact_driver_callback_API_device_links"] == 16 and driver["device_scope_noncrossed_and_exact"]
                   and driver["physical_staging_order_after_identity"] is True)
    passed = runtime_admitted and driver_pass
    return {
        "study": STUDY, "status": "complete" if passed else "registered-generated-gate-missed",
        "generated_only": True, "copied_source_node_lineage_promoted": False, "raw_trace_exported": False,
        "prior_E342_E358_E365_dispositions_unchanged": True,
        "runtime_comparison_admitted": runtime_admitted, "explicit_driver_exact_link_gate": driver_pass,
        "explicit_driver_resolves_runtime_link_gap": passed and not runtime["device_scope_noncrossed_and_exact"],
        "runtime": runtime, "driver": driver,
    }


def save(path, report):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii") as stream:
        json.dump(report, stream, sort_keys=True)
        stream.write("\n")


def main():
    parser = ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = contrast(read(args.runtime, "runtime"), read(args.driver, "driver"))
    except (Stop, OSError, UnicodeError) as error:
        report = {"study": STUDY, "status": "registered-generated-gate-missed", "generated_only": True,
                  "reason": str(error) if isinstance(error, Stop) else "private-wire-unreadable",
                  "raw_trace_exported": False, "prior_E342_E358_E365_dispositions_unchanged": True}
    save(args.output, report)
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())

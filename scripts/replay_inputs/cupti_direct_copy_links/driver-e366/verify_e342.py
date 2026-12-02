"""Independent exact parser for the generated direct CUPTI trace wire."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import re


STUDY = "kam-e342-direct-cupti-generated-graph-v1"
BYTES = (24576, 512)
M = (1 << 64) - 1
INTEGER = re.compile(r"[0-9]{1,20}\Z")
FN = {
    "cudaMemcpyAsync", "cudaMemcpyAsync_v3020", "cudaMemcpyAsync_ptsz", "cudaMemcpyAsync_ptsz_v7000",
    "cudaGraphLaunch", "cudaGraphLaunch_v10000", "cudaGraphLaunch_ptsz", "cudaGraphLaunch_ptsz_v10000",
}
COMMON_SCHEMA = {"mode": 2, "device": 3, "shape": 7, "replay": 4, "endpoint": 3}
TRACE_SCHEMA = {
    "ids": 4, "callback": 4, "runtime": 5, "driver": 5, "external": 2,
    "kernel": 14, "copy": 11, "loss": 3,
}


class Stop(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def integer(value):
    require(INTEGER.fullmatch(value) is not None, "noncanonical-numeric-field")
    parsed = int(value)
    require(parsed <= M and str(parsed) == value, "noncanonical-numeric-field")
    return parsed


def ints(values):
    return tuple(map(integer, values))


def fingerprint():
    state = 14695981039346656037
    for case in range(8):
        inputs = [
            ((i + 1) * 1151 + 49 * 313 + (case + 1) * 9209) ^ ((i % 19) * (case + 23))
            for i in range(3072)
        ]
        labels = [((i + 5) * 1291 + (case + 7) * 2287 + 48 * 187) ^ (i * i + case * 451)
                  for i in range(64)]
        first = [((entry ^ 0x2301000011) + 3 * labels[i % 64]) & M for i, entry in enumerate(inputs)]
        second = [((entry ^ 0x2302000013) + 3 * first[i]) & M for i, entry in enumerate(labels)]
        for word in first + second:
            for byte in word.to_bytes(8, "little"):
                state = ((state ^ byte) * 1099511628211) & M
    return f"{state:016x}"


def read_wire(path, profile):
    require(0 < path.stat().st_size <= 524288, "private-wire-outside-cap")
    return decode(path.read_text(encoding="ascii"), profile)


def decode(text, profile):
    schema = COMMON_SCHEMA | (TRACE_SCHEMA if profile else {})
    require(text.endswith("\n"), "incomplete-private-wire")
    lines = text.splitlines()
    require(10 <= len(lines) <= 4096, "private-wire-line-count")
    rows = defaultdict(list)
    for line in lines:
        label, *fields = line.split("\t")
        require(label in schema and len(fields) == schema[label], "unexpected-wire-record-or-arity")
        rows[label].append(tuple(fields))
    return rows


def only(rows, kind):
    require(len(rows[kind]) == 1, "missing-or-duplicate-" + kind)
    return rows[kind][0]


def verify_common(rows, traced, expected):
    mode, version = only(rows, "mode")
    require(mode == ("trace" if traced else "control"), "crossed-control-or-trace-wire")
    require(integer(version) == (26 if traced else 0), "unexpected-cupti-version")
    require(only(rows, "device") == ("NVIDIA L4", "12080", "48"), "unregistered-device-or-shape")
    require(ints(only(rows, "shape")) == (2, 1, 24, 1, 128, *BYTES), "construction-shape-mismatch")
    replay = [ints(row) for row in rows["replay"]]
    require(sorted(replay) == [(i, 3 * i + 1, 3 * i + 2, 3 * i + 3) for i in range(8)], "wrong-replay-roster")
    require(only(rows, "endpoint") == ("8", "25088", expected), "independent-generated-endpoint-mismatch")
    return integer(version)


def api_rows(rows, label):
    result = {}
    for cbid, correlation, start, end, status in (ints(row) for row in rows[label]):
        require(correlation > 0 and correlation not in result, "duplicate-or-zero-" + label + "-correlation")
        result[correlation] = (cbid, start, end, status)
    return result


def verify(control, trace):
    expected = fingerprint()
    verify_common(control, False, expected)
    version = verify_common(trace, True, expected)
    graph, executable, node_a, node_b = ints(only(trace, "ids"))
    require(graph > 0 and executable > 0 and 0 < node_a != node_b and node_b > 0, "missing-source-lineage")
    losses, decode_error, buffers = only(trace, "loss")
    require(losses == decode_error == "0" and integer(buffers) > 0, "cupti-drop-or-buffer-failure")

    runtime = api_rows(trace, "runtime")
    driver = api_rows(trace, "driver")
    scoped = {}
    for op, corr in (ints(row) for row in trace["external"]):
        require(1 <= op <= 24 and corr in runtime.keys() | driver.keys(), "unbound-external-correlation")
        require(corr not in scoped, "duplicate-external-correlation")
        scoped[corr] = op

    callbacks = {}
    for op, cbid, corr, function in trace["callback"]:
        op, cbid, corr = ints((op, cbid, corr))
        require(1 <= op <= 24 and op not in callbacks, "missing-or-duplicate-runtime-callback")
        require(function in FN and ("GraphLaunch" in function) == (op % 3 == 0), "wrong-runtime-function")
        require(scoped.get(corr) == op and corr in runtime, "runtime-callback-external-link-missing")
        code, start, end, status = runtime[corr]
        require(cbid == code and 0 < start <= end and status == 0, "runtime-activity-disagrees-with-callback")
        callbacks[op] = corr
    require(set(callbacks) == set(range(1, 25)), "missing-runtime-callbacks")
    require(all(corr not in runtime or corr == callbacks[op] for corr, op in scoped.items()),
            "unexpected-scoped-runtime-activity")

    def explicit_link(corr, use_driver=False):
        op = scoped.get(corr)
        if op is None:
            return None
        if not use_driver and callbacks.get(op) == corr:
            return op
        require(corr in driver, "activity-lacks-driver-correlation")
        _, start, end, status = driver[corr]
        require(0 < start <= end and status == 0, "bad-linked-driver-activity")
        return op

    kernels = defaultdict(dict)
    contexts = set()
    windows = {}
    for row in trace["kernel"]:
        corr, got_graph, node_id, start, end, gx, gy, gz, bx, by, bz, context, stream = ints(row[:-1])
        op = explicit_link(corr)
        require(op is not None and op % 3 == 0, "graph-kernel-is-unlinked")
        require(got_graph and node_id, "activity-graph-or-node-id-unavailable")
        require(got_graph != executable or executable == graph, "activity-graph-id-is-executable-id")
        require(got_graph == graph and node_id in (node_a, node_b), "activity-source-node-id-mismatch")
        require(row[-1] == "e323_same_symbol" and (gx, gy, gz, bx, by, bz) ==
                (24 if node_id == node_a else 1, 1, 1, 128, 1, 1), "kernel-symbol-or-grid-mismatch")
        require(node_id not in kernels[op], "duplicate-node-within-replay")
        require(0 < start < end, "kernel-timestamps-unavailable")
        contexts.add(context)
        kernels[op][node_id] = (start, end)
    require(set(kernels) == set(range(3, 25, 3)), "missing-linked-kernel-replay")
    for op, pair in kernels.items():
        require(set(pair) == {node_a, node_b}, "incomplete-source-node-pair")
        require(pair[node_a][1] <= pair[node_b][0], "constructed-edge-order-failed")
        windows[op] = (pair[node_a][0], pair[node_b][1])

    copies = {}
    streams = set()
    for row in trace["copy"]:
        corr, runtime_corr, got_graph, node, start, end, size, copies_count, context, stream = ints(row[:-1])
        require(row[-1] in ("d2d", "other"), "unregistered-copy-type")
        if row[-1] == "other":
            require(corr not in scoped and runtime_corr not in scoped and got_graph == node == 0,
                    "non-d2d-copy-inside-replay")
            continue
        driver_op = explicit_link(corr, use_driver=True)
        runtime_op = scoped.get(runtime_corr)
        require(runtime_corr == 0 or (runtime_op is not None and callbacks[runtime_op] == runtime_corr),
                "copy-runtime-link-disagrees-with-callback")
        require(driver_op is not None or runtime_op is not None, "copy-has-no-direct-link")
        require(driver_op is None or runtime_op is None or driver_op == runtime_op, "copy-link-crosses-replays")
        op = runtime_op or driver_op
        require(op % 3 in (1, 2) and op not in copies, "duplicate-or-mislinked-copy")
        require(got_graph == node == 0 and size == BYTES[(op - 1) % 3] and copies_count == 1,
                "copy-size-or-lineage-mismatch")
        require(0 < start < end, "copy-timestamps-unavailable")
        contexts.add(context)
        streams.add(stream)
        copies[op] = (start, end)
    require(set(copies) == {op for op in range(1, 25) if op % 3}, "incomplete-copy-roster")
    require(len(contexts) == len(streams) == 1, "ambiguous-context-or-copy-stream")
    previous = 0
    for op in range(3, 25, 3):
        input_copy, label_copy, engine = copies[op - 2], copies[op - 1], windows[op]
        require(previous <= input_copy[0] and input_copy[1] <= label_copy[0]
                and label_copy[1] <= engine[0], "staging-order-outside-replay")
        previous = engine[1]

    return {
        "study": STUDY, "status": "direct-node-observability-passed",
        "generated_only": True, "width": 48, "cuda_runtime": 12080,
        "cupti_api": version, "independent_endpoint_checksum": expected,
        "verified_cases_per_arm": 8, "verified_words_per_arm": 25088,
        "linked_runtime_operations": len(callbacks), "linked_source_nodes": len(trace["kernel"]),
        "linked_external_d2d_copies": len(copies), "dropped_records": 0,
        "raw_trace_exported": False, "e341_stop_superseded": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    status = 0
    try:
        report = verify(read_wire(args.control, False), read_wire(args.trace, True))
    except (Stop, OSError, UnicodeError) as problem:
        status = 2
        report = {
            "study": STUDY, "status": "direct-node-observability-stopped",
            "reason": str(problem) if isinstance(problem, Stop) else "private-wire-unreadable",
            "generated_only": True, "raw_trace_exported": False, "e341_stop_superseded": False,
        }
    with args.output.open("x", encoding="ascii") as file:
        json.dump(report, file, sort_keys=True)
        file.write("\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline, generated-only reinterpretation of the immutable E342 private wires."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import sys


STUDY = "kam-e358-e342-executable-identity-diagnostic-v1"
PARENT_STOP = "activity-graph-id-is-executable-id"
PARENT_SHA = "14b2691ea4945851b1c0062282cd9579a3bed1101e007b1677a60748ed167d5f"
PARSER_SHA = "0cbd993d489ef07462486c79965144959464940f3a112377e22802d9317a93bd"
STAGE_SHA = "47a1eafe244b2bd8437a6a03e5636fe3e41516f255c6e2e280b6ec5950f8a0ac"
WIRE_CAP = 524288
JSON_CAP = 4096
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


class Stop(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def digest(value):
    return sha256(value).hexdigest()


def bounded(path, limit, expected=None):
    with path.open("rb") as stream:
        value = stream.read(limit + 1)
    require(0 < len(value) <= limit, "input-size")
    if expected is not None:
        require(DIGEST.fullmatch(expected) and digest(value) == expected, "input-sha256")
    return value


def inherited(stage):
    bounded(stage / "E342_STAGE.sha256", JSON_CAP, STAGE_SHA)
    source = bounded(stage / "verify_e342.py", 32768, PARSER_SHA)
    spec = importlib.util.spec_from_loader("verified_e342", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, "verified_e342.py", "exec"), module.__dict__)
    return module


def unique_json(value):
    def pairs(items):
        result = dict(items)
        require(len(result) == len(items), "duplicate-json-key")
        return result

    def bad_constant(_):
        raise Stop("invalid-json-constant")

    return json.loads(value, object_pairs_hook=pairs, parse_constant=bad_constant)


def write_exclusive(path, value):
    payload = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def domain_from_construction(trace_bytes, old):
    """Only the sole preappearance construction row is interpreted, without activity IDs."""
    require(trace_bytes.endswith(b"\n") and b"\r" not in trace_bytes, "wire-framing")
    ids = None
    activity_started = False
    for line in trace_bytes.split(b"\n"):
        label = line.partition(b"\t")[0]
        if label == b"ids":
            require(ids is None and not activity_started, "construction-row-order")
            ids = line
        if label in (b"callback", b"runtime", b"driver", b"external", b"kernel", b"copy", b"loss"):
            activity_started = True
    require(ids is not None, "construction-row-missing")
    fields = ids.decode("ascii").split("\t")[1:]
    require(len(fields) == 4, "construction-row-arity")
    source, executable, node_a, node_b = old.ints(fields)
    require(0 < source < 2**32 and 0 < executable < 2**32 and source != executable
            and 0 < node_a != node_b and node_b > 0, "construction-domains")
    return {
        "study": STUDY,
        "identity_source": "E342-typed-prelaunch-cuptiGetGraphExecId",
        "trace_sha256": digest(trace_bytes),
        "construction_row_sha256": digest(ids + b"\n"),
        "parent_parser_sha256": PARSER_SHA,
        "source_graph_id": source,
        "executable_graph_id": executable,
    }


def unique_scoped_operations(rows, old):
    runtime = old.api_rows(rows, "runtime")
    driver = old.api_rows(rows, "driver")
    scoped = {}
    for op, corr in map(old.ints, rows["external"]):
        require(1 <= op <= 24 and corr in runtime.keys() | driver.keys() and corr not in scoped, "external-link")
        scoped[corr] = op
    callbacks = {}
    for op, cbid, corr, function in rows["callback"]:
        op, cbid, corr = old.ints((op, cbid, corr))
        require(1 <= op <= 24 and op not in callbacks and function in old.FN
                and ("GraphLaunch" in function) == (op % 3 == 0), "runtime-callback")
        require(scoped.get(corr) == op and corr in runtime, "callback-link")
        code, start, end, status = runtime[corr]
        require(cbid == code and 0 < start <= end and status == 0, "callback-activity")
        callbacks[op] = corr
    require(set(callbacks) == set(range(1, 25)), "callback-roster")
    require(all(corr not in runtime or corr == callbacks[op] for corr, op in scoped.items()), "extra-runtime")

    def resolve(corr, driver_only=False):
        op = scoped.get(corr)
        if op is None or (not driver_only and callbacks.get(op) == corr):
            return op
        require(corr in driver, "driver-link")
        _, start, end, status = driver[corr]
        require(0 < start <= end and status == 0, "driver-activity")
        return op

    return scoped, callbacks, resolve


def grouped_kernels(kernels, resolve):
    result = defaultdict(list)
    for corr, _, _, start, end, _, _, _, _, _, _, context, _ in kernels:
        op = resolve(corr)
        require(op in range(3, 25, 3), "kernel-launch-link")
        result[op].append((start, end, context))
    require(set(result) == set(range(3, 25, 3)) and all(len(pair) == 2 for pair in result.values()),
            "kernel-launch-roster")
    return result


def exact_copies(rows, old, scoped, callbacks, resolve, kernels):
    """Validate D2D identity independently of which linked kernel is node A or B."""
    windows = {}
    contexts = {context for pair in kernels.values() for _, _, context in pair}
    streams = set()
    for row in rows["copy"]:
        corr, runtime_corr, graph, node, start, end, size, count, context, stream = old.ints(row[:-1])
        require(row[-1] in ("d2d", "other"), "copy-type")
        if row[-1] == "other":
            require(corr not in scoped and runtime_corr not in scoped and graph == node == 0, "unscoped-copy")
            continue
        driver_op = resolve(corr, driver_only=True)
        runtime_op = scoped.get(runtime_corr)
        require(runtime_corr == 0 or (runtime_op is not None and callbacks[runtime_op] == runtime_corr),
                "copy-runtime-link")
        require(driver_op is not None or runtime_op is not None, "copy-link")
        require(driver_op is None or runtime_op is None or driver_op == runtime_op, "crossed-copy-link")
        op = runtime_op or driver_op
        require(op % 3 in (1, 2) and op not in windows, "copy-op")
        require(graph == node == 0 and size == old.BYTES[(op - 1) % 3] and count == 1
                and 0 < start < end, "copy-structure")
        contexts.add(context)
        streams.add(stream)
        windows[op] = (start, end)
    require(set(windows) == {op for op in range(1, 25) if op % 3}
            and len(contexts) == len(streams) == 1, "copy-roster-context-stream")
    return windows


def kernel_and_staging_clocks(kernels, copies=None):
    previous = 0
    for op in range(3, 25, 3):
        (a0, a1, _), (b0, b1, _) = sorted(kernels[op])
        require(0 < a0 < a1 <= b0 < b1, "kernel-clock-order")
        if copies is not None:
            x0, x1 = copies[op - 2]
            y0, y1 = copies[op - 1]
            require(previous <= x0 < x1 <= y0 < y1 <= a0, "copy-clock-order")
        previous = b1


def check(action, exceptions):
    try:
        return True, action()
    except exceptions:
        return False, None


def analyze(old, control_bytes, trace_bytes, independent_domain, original_stop):
    require(independent_domain == domain_from_construction(trace_bytes, old), "independent-domain-disagrees")
    require(original_stop == {
        "study": old.STUDY, "status": "direct-node-observability-stopped", "reason": PARENT_STOP,
        "generated_only": True, "raw_trace_exported": False, "e341_stop_superseded": False,
    }, "parent-stop-record-disagrees")
    require(b"\r" not in control_bytes, "wire-framing")
    control = old.decode(control_bytes.decode("ascii"), False)
    trace = old.decode(trace_bytes.decode("ascii"), True)
    try:
        old.verify(control, trace)
    except old.Stop as failure:
        require(str(failure) == PARENT_STOP, "parent-stop-not-reproduced")
    else:
        raise Stop("parent-stop-not-reproduced")

    source, executable, node_a, node_b = old.ints(old.only(trace, "ids"))
    known_errors = (Stop, old.Stop)
    # Parse every kernel row before testing the prospective single graph domain.
    kernels = [old.ints(row[:-1]) for row in trace["kernel"]]
    expected_exec = len(kernels) == 16 and all(row[1] == executable for row in kernels)
    expected_nodes = Counter(row[2] for row in kernels) == {node_a: 8, node_b: 8}
    callback_links, links = check(lambda: unique_scoped_operations(trace, old), known_errors)
    kernel_links = None
    elapsed = None
    copy_structure = None
    copy_clocks = None
    if callback_links:
        scoped, callbacks, resolve = links
        kernel_links, groups = check(lambda: grouped_kernels(kernels, resolve), known_errors)
        if kernel_links:
            elapsed, _ = check(lambda: kernel_and_staging_clocks(groups), known_errors)
            copy_structure, copies = check(lambda: exact_copies(trace, old, scoped, callbacks, resolve, groups),
                                           known_errors)
            if copy_structure:
                copy_clocks, _ = check(lambda: kernel_and_staging_clocks(groups, copies), known_errors)

    preserved_edge = None
    remaining_original = None
    if expected_exec and expected_nodes:
        # Alter only the already verified graph-domain field, in memory, to run the immutable parser.
        translated = defaultdict(list, trace)
        translated["kernel"] = [(row[0], str(source), *row[2:]) for row in trace["kernel"]]
        remaining_original, _ = check(lambda: old.verify(control, translated), known_errors)
        if kernel_links:
            def original_edge():
                by_launch = defaultdict(dict)
                for corr, _, node, start, end, *_ in kernels:
                    op = resolve(corr)
                    require(node not in by_launch[op], "duplicate-source-node")
                    by_launch[op][node] = (start, end)
                require(all(set(pair) == {node_a, node_b} and pair[node_a][1] <= pair[node_b][0]
                            for pair in by_launch.values()), "source-edge")
            preserved_edge, _ = check(original_edge, known_errors)

    return {
        "study": STUDY, "generated_only": True, "parent_stop_reproduced": True,
        "e342_disposition_unchanged": True, "raw_trace_exported": False,
        "all_sixteen_executable_graph_ids": expected_exec,
        "all_sixteen_original_source_node_ids": expected_nodes,
        "all_callback_activity_links": callback_links, "all_kernel_launch_links": kernel_links,
        "all_linked_kernel_pairs_elapsed_order": elapsed,
        "original_node_a_to_b_elapsed_order": preserved_edge,
        "all_external_d2d_copy_structure_and_links": copy_structure,
        "all_external_d2d_staging_elapsed_order": copy_clocks,
        "all_remaining_original_checks_exact": remaining_original,
        "clone_lineage_needed_for_node_attribution": expected_exec and not expected_nodes,
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("--original-stage", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--trace-sha256", required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    seal = sub.add_parser("seal-domain")
    seal.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--control", type=Path, required=True)
    verify.add_argument("--control-sha256", required=True)
    verify.add_argument("--domain", type=Path, required=True)
    verify.add_argument("--domain-sha256", required=True)
    verify.add_argument("--parent-stop", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        old = inherited(args.original_stage)
        trace = bounded(args.trace, WIRE_CAP, args.trace_sha256)
        if args.mode == "seal-domain":
            result = domain_from_construction(trace, old)
        else:
            control = bounded(args.control, WIRE_CAP, args.control_sha256)
            domain = unique_json(bounded(args.domain, JSON_CAP, args.domain_sha256))
            parent = unique_json(bounded(args.parent_stop, JSON_CAP, PARENT_SHA))
            result = analyze(old, control, trace, domain, parent)
        write_exclusive(args.output, result)
    except (OSError, UnicodeError, ValueError, RuntimeError):
        # This CLI intentionally emits no input-dependent paths, IDs or malformed text.
        print("E358 stopped before a sealed diagnostic could be written", file=sys.stderr)
        return 2
    return int(args.mode == "verify" and result["all_remaining_original_checks_exact"] is not True)


if __name__ == "__main__":
    raise SystemExit(main())

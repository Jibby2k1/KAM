"""Read-only diagnosis of generated E358 private copy gates in place."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from verify_e358 import (
    JSON_CAP, PARENT_SHA, WIRE_CAP, Stop, analyze, bounded, digest, domain_from_construction,
    exact_copies, grouped_kernels, inherited, unique_json, unique_scoped_operations, write_exclusive,
)


SAFE_PARENT = "857759c830f7cc50485370e65d441b3524f4c8570dcc0f013c368da25ab56677"
FIRST_REASONS = {
    "copy-type", "unscoped-copy", "driver-link", "driver-activity", "copy-runtime-link",
    "copy-link", "crossed-copy-link", "copy-op", "copy-structure", "copy-roster-context-stream",
    "noncanonical-numeric-field",
}


def classify(original, trace):
    scoped, callbacks, resolve = unique_scoped_operations(trace, original)
    kernels = grouped_kernels([original.ints(row[:-1]) for row in trace["kernel"]], resolve)
    first = None
    try:
        exact_copies(trace, original, scoped, callbacks, resolve, kernels)
    except (Stop, original.Stop) as exc:
        first = str(exc)
        if first not in FIRST_REASONS:
            raise Stop("unregistered-copy-failure") from None
    counts = Counter()
    linked = Counter()
    for row in trace["copy"]:
        corr, runtime, graph, node, start, end, size, count, _, _ = original.ints(row[:-1])
        if row[-1] != "d2d":
            counts["non_d2d_rows"] += 1
            if corr in scoped or runtime in scoped or graph or node:
                counts["non_d2d_inside_registered_scope"] += 1
            continue
        counts["d2d_rows"] += 1
        counts["copy_count_" + ("zero" if count == 0 else "one" if count == 1 else "other")] += 1
        counts["runtime_correlation_" + ("zero" if runtime == 0 else
                "all_ones_u32" if runtime == 2**32-1 else "ordinary")] += 1
        if graph or node:
            counts["nonzero_graph_or_node_on_staging_copy"] += 1
        if not 0 < start < end:
            counts["timestamps_not_strict_positive"] += 1
        driver_op = None
        try:
            driver_op = resolve(corr, driver_only=True)
        except Stop as exc:
            if str(exc) not in {"driver-link","driver-activity"}:
                raise
            counts[str(exc)] += 1
        runtime_op = scoped.get(runtime)
        if runtime and (runtime_op is None or callbacks[runtime_op] != runtime):
            runtime_op = None
            counts["nonzero_runtime_field_lacks_matching_callback"] += 1
        if driver_op and runtime_op and driver_op != runtime_op:
            counts["driver_and_runtime_links_cross"] += 1
            continue
        op = runtime_op or driver_op
        if op is None:
            counts["neither_exact_link"] += 1
        elif op % 3 not in (1, 2):
            counts["link_points_to_launch"] += 1
        else:
            linked[op] += 1
            if size != original.BYTES[(op-1) % 3]:
                counts["linked_bytes_mismatch"] += 1
    return {"strict_first_failure":first, "field_check_counts":dict(counts),
            "staging_operations_with_single_link":sum(count == 1 for count in linked.values()),
            "staging_operations_with_duplicate_links":sum(count > 1 for count in linked.values()),
            "staging_operations_expected":16}


def main():
    parser=ArgumentParser(description=__doc__)
    for field in ("original-stage","parent-stop","e358-output","trace","control","wire-pins","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    args=parser.parse_args()
    old=inherited(args.original_stage)
    pins=bounded(args.wire_pins,256).decode("ascii").splitlines()
    if len(pins)!=2:
        raise Stop("wire-pin-count")
    trace=bounded(args.trace,WIRE_CAP,pins[0])
    control=bounded(args.control,WIRE_CAP,pins[1])
    parent=unique_json(bounded(args.parent_stop,JSON_CAP,PARENT_SHA))
    safe=bounded(args.e358_output,JSON_CAP,SAFE_PARENT)
    reproduced=analyze(old,control,trace,domain_from_construction(trace,old),parent)
    if reproduced!=unique_json(safe) or reproduced["all_external_d2d_copy_structure_and_links"] is not False:
        raise Stop("E358_frozen_copy_failure_not_reproduced")
    result=classify(old,old.decode(trace.decode("ascii"),True))
    if result["strict_first_failure"] is None:
        raise Stop("E358_declared_copy_failure_unexplained")
    write_exclusive(args.output,{"study":"kam-e365-generated-cupti-copy-diagnostic-v1",
        "generated_only":True,"prior_safe_sha256":digest(safe),"prior_disposition_unchanged":True,
        "raw_trace_or_identifiers_exported":False,**result})


if __name__=="__main__":
    main()

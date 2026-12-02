"""Generated E372 lineage grade. Source identity is established before layout checks."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from verify_e342 import Stop, ints, only, require
from verify_e366 import LAUNCH_OPS, SCHEMA, callbacks, grade, save


STUDY = "kam-e372-generated-source-node-provenance-v1"
MODES = {"clone128": 12080, "fields134": 13040}
LINEAGE = {"lineage-mode": 1, "abi": 2, "original": 3, "template-link": 3,
           "resources": 6, "kernel-origin": 5, "driver-api": 1}


def decode(data, expected):
    require(0 < len(data) <= 524288 and data.endswith(b"\n") and b"\r" not in data, "wire-boundary")
    lines = data.decode("ascii").splitlines()
    require(10 <= len(lines) <= 4096, "wire-line-count")
    rows = defaultdict(list)
    for line in lines:
        label, *fields = line.split("\t")
        arity = (SCHEMA | LINEAGE).get(label)
        require(arity is not None and arity == len(fields), "wire-record-or-arity")
        rows[label].append(tuple(fields))
    require(only(rows, "lineage-mode") == (expected,) and only(rows, "lane") == ("driver",),
            "unregistered-lineage-mode-or-lane")
    api_headers, api_library = ints(only(rows, "abi"))
    require(api_headers == api_library and only(rows, "mode") == ("trace", str(api_library)),
            "header-runtime-activity-ABI-mismatch")
    require(api_library == 26 if expected == "clone128" else 26 < api_library < 128,
            "unregistered-activity-ABI")
    require(only(rows, "device") == ("NVIDIA L4", str(MODES[expected]), "48"), "unregistered-device-runtime")
    driver_api = ints(only(rows, "driver-api"))[0]
    require(MODES[expected] <= driver_api <= 20000, "active-driver-API-outside-compatibility-floor")
    return rows, api_library, driver_api


def construction(rows, mode):
    source_graph, source_a, source_b = ints(only(rows, "original"))
    template_graph, executable, template_a, template_b = ints(only(rows, "ids"))
    require(all((source_graph, source_a, source_b, template_graph, executable, template_a, template_b))
            and source_a != source_b and template_a != template_b, "invalid-typed-construction-identities")
    links = sorted((role, *ints((origin, template))) for role, origin, template in rows["template-link"])
    require(links == [("A", source_a, template_a), ("B", source_b, template_b)], "typed-map-identity-disagreement")
    if mode == "clone128":
        require(len({source_graph, template_graph, executable}) == 3
                and len({source_a, source_b, template_a, template_b}) == 4, "typed-clone-map-not-injective")
        require(not rows["kernel-origin"], "origin-fields-outside-registered-ABI")
    else:
        require(source_graph == template_graph != executable and (source_a, source_b) == (template_a, template_b),
                "unregistered-fields-construction")
    return (source_graph, source_a, source_b), (template_graph, executable, template_a, template_b)


def operand_gate(rows):
    # Only toolkit metadata is normalized in memory after exact measured runtime/ABI equality.
    parent_rows = defaultdict(list, {key: list(rows[key]) for key in SCHEMA})
    parent_rows["mode"] = [("trace", "26")]
    parent_rows["device"] = [("NVIDIA L4", "12080", "48")]
    retained = grade(parent_rows, "driver")
    passed = all((
        retained["independent_endpoint_exact"], retained["no_lost_activity_or_callback_errors"],
        retained["all_exact_graph_launch_windows"], retained["all_graph_activity_executable_ids"],
        retained["all_graph_kernel_context_ids_match"], retained["D2D_sizes_and_counts_exact"],
        retained["all_D2D_stream_and_context_match_typed_getters"], retained["driver_copy_callback_API_scopes"] == 16,
        retained["runtime_copy_callback_observed_count"] == 0, retained["device_runtime_corr_zero_count"] == 16,
        retained["exact_driver_callback_API_device_links"] == 16, retained["device_scope_noncrossed_and_exact"],
        retained["physical_staging_order_after_identity"] is True,
    ))
    return passed, retained


def kernel_lineage(rows, mode, origin, registered):
    source_graph, a, b = origin
    template_graph, executable, ta, tb = registered
    if mode == "clone128":
        node_map = {(executable, ta): (source_graph, a), (executable, tb): (source_graph, b)}
        by_activity = None
    else:
        by_activity = {}
        for raw in rows["kernel-origin"]:
            corr, graph, node, og, on = ints(raw)
            key = (corr, graph, node)
            require(key not in by_activity, "duplicate-kernel-origin-record")
            by_activity[key] = (og, on)
        kernel_keys = [ints(row[:3]) for row in rows["kernel"]]
        require(len(kernel_keys) == 16 and len(set(kernel_keys)) == 16
                and set(kernel_keys) == set(by_activity), "missing-or-unbound-kernel-origin-record")
        node_map = None

    scopes, _, _, _ = callbacks(rows, "driver")
    linked = defaultdict(dict)
    traced_forward = defaultdict(set)
    traced_reverse = defaultdict(set)
    found = duplicate = outside = raw_source = raw_template = 0
    for raw in rows["kernel"]:
        corr, graph, activity_node, start, end, gx, gy, gz, bx, by, bz, _, _ = ints(raw[:-1])
        op = scopes.get(corr)
        raw_source += activity_node in (a, b)
        raw_template += activity_node in (ta, tb)
        evidence = node_map.get((graph, activity_node)) if by_activity is None else by_activity[(corr, graph, activity_node)]
        if op not in LAUNCH_OPS or graph != executable or evidence not in ((source_graph, a), (source_graph, b)):
            outside += 1
            continue
        found += 1
        source = evidence[1]
        traced_forward[activity_node].add(source)
        traced_reverse[source].add(activity_node)
        if source in linked[op]:
            duplicate += 1
            continue
        linked[op][source] = (start, end, (gx, gy, gz, bx, by, bz))

    one_to_one = (
        len(traced_forward) == len(traced_reverse) == 2
        and all(len(matches) == 1 for matches in (*traced_forward.values(), *traced_reverse.values()))
    )
    mapped_pairs = sum(set(pair) == {a, b} for pair in linked.values())
    # Shapes and elapsed edge are checked only after the original source IDs are already joined.
    layouts = True
    edges = True
    for view in linked.values():
        if set(view) != {a, b}:
            continue
        early, late = view[a], view[b]
        layouts &= early[2] == (24, 1, 1, 128, 1, 1) and late[2] == (1, 1, 1, 128, 1, 1)
        edges &= 0 < early[0] < early[1] <= late[0] < late[1]
    return {
        "matched_kernel_source_records": found,
        "unmapped_kernel_source_records": outside,
        "raw_kernel_node_equals_original_template_count": raw_source,
        "raw_kernel_node_equals_instantiated_template_count": raw_template,
        "exact_both_source_nodes_replay_count": mapped_pairs,
        "duplicate_source_role_within_launch_count": duplicate,
        "stable_bijective_executable_to_source_nodes": one_to_one,
        "source_resolved_layout_exact": layouts if mapped_pairs else None,
        "source_resolved_edge_chronology_exact": edges if mapped_pairs else None,
        "all_lineage_checks_exact": (found == 16 and outside == duplicate == 0 and mapped_pairs == 8
                                     and one_to_one and layouts and edges),
    }


def assess(data, mode):
    rows, abi, driver_api = decode(data, mode)
    original, template = construction(rows, mode)
    seen = ints(only(rows, "resources"))
    require(all(v <= 4096 for v in seen), "resource-counter-cap")
    clone_scope = seen[:3] == (1, 2, 0) and seen[-1] == 1 if mode == "clone128" else None
    came_through_parent, operand = operand_gate(rows)
    lineage = kernel_lineage(rows, mode, original, template) if came_through_parent else None
    passed = (lineage is not None and lineage["all_lineage_checks_exact"] and clone_scope is not False)
    if not came_through_parent:
        reason = "parent-generated-driver-copy-or-launch-gate-missed"
    elif lineage["matched_kernel_source_records"] != 16:
        reason = "native-activity-source-join-missing"
    elif not lineage["all_lineage_checks_exact"]:
        reason = "native-activity-source-join-inconsistent"
    elif clone_scope is False:
        reason = "template-clone-lifecycle-scope-missed"
    else:
        reason = None
    return {
        "study": STUDY, "generated_only": True, "status": "source-node-provenance-passed" if passed
        else "registered-source-node-stop", "reason": reason,
        "protocol_mode": mode, "cuda_runtime": MODES[mode], "cupti_api": abi, "driver_api_version": driver_api,
        "typed_host_mapping_exact": True,
        "resource_event_counts": {"during_explicit_clone": list(seen[:3]), "during_instantiation": list(seen[3:])},
        "resource_payload_dereferenced": False, "template_clone_lifecycle_scope_exact": clone_scope,
        "parent_driver_copy_and_launch_conditions_exact": came_through_parent,
        "parent_driver_copy_and_launch_aggregate": operand,
        "lineage": lineage, "raw_trace_exported": False, "prior_E342_E358_E365_E366_unchanged": True,
        "identity_inferred_from_symbol_grid_or_timing": False,
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("--mode", choices=tuple(MODES), required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.trace.open("rb") as stream:
            raw = stream.read(524289)
        result = assess(raw, args.mode)
    except (OSError, UnicodeError, Stop) as failure:
        result = {"study": STUDY, "generated_only": True, "status": "registered-source-node-stop",
                  "reason": str(failure) if isinstance(failure, Stop) else "private-wire-unreadable",
                  "protocol_mode": args.mode, "raw_trace_exported": False,
                  "prior_E342_E358_E365_E366_unchanged": True}
    save(args.output, result)
    return 0 if result["status"] == "source-node-provenance-passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

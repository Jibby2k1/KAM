"""Deterministic E372 identity gates and adversarial fixtures, entirely offline."""
from copy import deepcopy
from pathlib import Path
import json
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory

from fixture_e366 import make, wire
from inspect_toolchain_e372 import metadata
from verify_e342 import Stop
from verify_e372 import assess


def panel(mode, linked):
    rows = make("driver")
    a, b = 101, 211
    ta, tb = (301, 311) if mode == "clone128" else (a, b)
    original_graph, template_graph = (7, 11) if mode == "clone128" else (11, 11)
    for row in rows:
        if row[0] == "ids":
            row[1:] = [template_graph, 13, ta, tb]
        if mode == "fields134":
            if row[0] == "mode":
                row[2] = 37
            if row[0] == "device":
                row[2] = 13040
    abi = 26 if mode == "clone128" else 37
    rows += [
        ["lineage-mode", mode], ["abi", abi, abi], ["driver-api", 13040], ["original", original_graph, a, b],
        ["template-link", "A", a, ta], ["template-link", "B", b, tb],
        ["resources", *(1, 2, 0, 0, 0, 1)] if mode == "clone128" else ["resources", *(0, 0, 0, 0, 0, 1)],
    ]
    for row in [r for r in rows if r[0] == "kernel"]:
        role_a = row[3] == 501  # Generated known ID assignment, never a grade feature.
        if mode == "clone128" and linked:
            row[3] = ta if role_a else tb
        if mode == "fields134":
            rows.append(["kernel-origin", row[1], row[2], row[3], original_graph, (a if role_a else b) if linked else 0])
    return rows


def one(rows, kind, number=0):
    return [row for row in rows if row[0] == kind][number]


def stop(rows, mode, reason):
    try:
        assess(wire(rows), mode)
    except Stop as exc:
        assert str(exc) == reason
    else:
        raise AssertionError(reason)


def main():
    clone = panel("clone128", True)
    exact = assess(wire(clone), "clone128")
    assert exact["status"] == "source-node-provenance-passed"
    assert exact["lineage"]["matched_kernel_source_records"] == 16
    assert exact["lineage"]["raw_kernel_node_equals_original_template_count"] == 0
    assert exact["lineage"]["raw_kernel_node_equals_instantiated_template_count"] == 16
    assert exact["lineage"]["exact_both_source_nodes_replay_count"] == 8
    neither = assess(wire(panel("clone128", False)), "clone128")
    assert neither["reason"] == "native-activity-source-join-missing"
    assert neither["parent_driver_copy_and_launch_conditions_exact"]
    assert neither["template_clone_lifecycle_scope_exact"] and neither["typed_host_mapping_exact"]
    assert neither["lineage"]["matched_kernel_source_records"] == 0
    assert neither["lineage"]["source_resolved_layout_exact"] is None

    # Direct CUPTI source fields can establish lineage even when all raw executable IDs differ from original IDs.
    fields = panel("fields134", True)
    exact_fields = assess(wire(fields), "fields134")
    assert exact_fields["status"] == "source-node-provenance-passed"
    assert exact_fields["lineage"]["raw_kernel_node_equals_original_template_count"] == 0
    assert exact_fields["lineage"]["matched_kernel_source_records"] == 16
    assert exact_fields["lineage"]["stable_bijective_executable_to_source_nodes"]
    lost_fields = assess(wire(panel("fields134", False)), "fields134")
    assert lost_fields["reason"] == "native-activity-source-join-missing"
    assert lost_fields["lineage"]["matched_kernel_source_records"] == 0

    damaged = deepcopy(clone)
    one(damaged, "template-link", 1)[3] = 301
    stop(damaged, "clone128", "typed-map-identity-disagreement")
    stop(clone, "fields134", "unregistered-lineage-mode-or-lane")

    damaged = deepcopy(clone)
    one(damaged, "abi")[1] = 27
    stop(damaged, "clone128", "header-runtime-activity-ABI-mismatch")
    damaged = deepcopy(fields)
    one(damaged, "driver-api")[1] = 13020
    stop(damaged, "fields134", "active-driver-API-outside-compatibility-floor")
    damaged = deepcopy(fields)
    one(damaged, "kernel-origin", 1)[2] = 11
    stop(damaged, "fields134", "missing-or-unbound-kernel-origin-record")
    damaged = deepcopy(fields)
    damaged.append(deepcopy(one(damaged, "kernel-origin")))
    stop(damaged, "fields134", "duplicate-kernel-origin-record")
    damaged = deepcopy(fields)
    damaged.remove(one(damaged, "kernel-origin"))
    stop(damaged, "fields134", "missing-or-unbound-kernel-origin-record")

    damaged = deepcopy(clone)
    one(damaged, "resources")[2] = 0
    missing_events = assess(wire(damaged), "clone128")
    assert missing_events["reason"] == "template-clone-lifecycle-scope-missed"
    assert missing_events["lineage"]["all_lineage_checks_exact"]
    damaged = deepcopy(clone)
    d2d = next(row for row in damaged if row[0] == "copy" and row[-1] == "d2d")
    d2d[1] = 991
    no_driver_copy = assess(wire(damaged), "clone128")
    assert no_driver_copy["reason"] == "parent-generated-driver-copy-or-launch-gate-missed"
    assert no_driver_copy["lineage"] is None
    damaged = deepcopy(fields)
    one(damaged, "kernel-origin", 0)[5] = 211
    one(damaged, "kernel-origin", 1)[5] = 101
    assignment_switch = assess(wire(damaged), "fields134")
    assert assignment_switch["reason"] == "native-activity-source-join-inconsistent"
    assert assignment_switch["lineage"]["matched_kernel_source_records"] == 16
    assert not assignment_switch["lineage"]["stable_bijective_executable_to_source_nodes"]
    assert not assignment_switch["lineage"]["source_resolved_layout_exact"]
    assert not assignment_switch["lineage"]["source_resolved_edge_chronology_exact"]

    with TemporaryDirectory() as folder:
        root = Path(folder)
        trace = root / "trace.private.tsv"
        trace.write_bytes(wire(clone))
        safe = root / "safe.json"
        run([executable, "-B", str(Path(__file__).with_name("verify_e372.py")),
             "--mode", "clone128", "--trace", str(trace), "--output", str(safe)], check=True)
        assert json.loads(safe.read_text()) == exact and safe.stat().st_mode & 0o777 == 0o600
        for disallowed in ("source_graph_id", "graph_handle", "node_id", "correlation_id", "timestamps"):
            assert f'"{disallowed}"' not in safe.read_text()

    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "include").mkdir()
        include = root / "include"
        (include / "cuda.h").write_bytes(b"unsigned int mock_driver_header;")
        (include / "cupti_callbacks.h").write_bytes(
            b"CUpti_GraphData CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED")
        (include / "cupti_activity.h").write_bytes(b"CUpti_ActivityKernel9 CUpti_ActivityMemcpy6")
        (include / "cupti_version.h").write_bytes(b"CUPTI_API_VERSION 26")
        library = root / "libcupti.so"
        library.write_bytes(b"public generated stub bytes, not executable")
        version = root / "compiler.txt"
        version.write_bytes(b"Cuda compilation tools, release 12.8, V12.8.72\n")
        sample = root / "extras/CUPTI/samples/cuda_graphs_trace"
        sample.mkdir(parents=True)
        (sample / "synthetic.cu").write_bytes(
            b"CUpti_GraphData CUpti_ResourceData resourceDescriptor originalNode")
        receipt = metadata(root, include, library, version, "clone128")
        assert receipt["installed_vendor_sample_source_count"] == 1
        assert receipt["installed_vendor_sample_literal_markers"]["originalNode"]
        assert not receipt["installed_sample_marker_scan_authenticates_payload"] and not receipt["gpu_probed"]
        version.write_bytes(b"Cuda compilation tools, release 13.4, V13.4.57\n")
        try:
            metadata(root, include, library, version, "fields134")
        except Stop as failure:
            assert str(failure) == "expected-activity-schema-missing"
        else:
            raise AssertionError("13.4 accepted old activity fields")
        (include / "cupti_activity.h").write_bytes(
            b"CUpti_ActivityKernel13 CUpti_ActivityMemcpy7 sourceGraphId sourceGraphNodeId")
        assert metadata(root, include, library, version, "fields134")["official_toolchain_inventory_valid"]

    print("E372 generated verification passed: two ABI positives, two no-lineage probes, ten mutation gates, owner-only replay and CPU inventory negatives.")


if __name__ == "__main__":
    main()

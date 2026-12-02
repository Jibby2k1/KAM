"""Adversarial generated-only checks against the exact E342 fixture."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from verify_e358 import (
    PARENT_SHA, PARENT_STOP, Stop, analyze, bounded, digest, domain_from_construction,
    inherited, unique_json, write_exclusive,
)


FIXTURE_SHA = "45f36250ecae3269c0e60e8dbd064d64d9415d45f568593fb969859a372e9758"


def failure(action, detail):
    try:
        action()
    except Stop as exc:
        assert str(exc) == detail, str(exc)
    else:
        raise AssertionError(f"unexpectedly accepted {detail}")


def main(stage):
    old = inherited(stage)
    sys.modules["verify_e342"] = old
    fixture = {}
    source = bounded(stage / "fixture_e342.py", 32768, FIXTURE_SHA)
    exec(compile(source, "original_fixture_e342.py", "exec"), fixture)
    encode = fixture["encode"]
    control, source_rows = fixture["wires"]()
    control_bytes = encode(control).encode()
    rows = deepcopy(source_rows)
    for row in rows:
        if row[0] == "kernel":
            row[2] = 13
    trace = encode(rows).encode()
    expected_stop = (b'{"e341_stop_superseded": false, "generated_only": true, "raw_trace_exported": false, '
                     b'"reason": "activity-graph-id-is-executable-id", "status": "direct-node-observability-stopped", '
                     b'"study": "kam-e342-direct-cupti-generated-graph-v1"}\n')
    assert digest(expected_stop) == PARENT_SHA
    parent = unique_json(expected_stop)

    with TemporaryDirectory() as temporary:
        domain_file = Path(temporary) / "domain.json"
        write_exclusive(domain_file, domain_from_construction(trace, old))
        assert domain_file.stat().st_mode & 0o777 == 0o600
        domain_hash = digest(domain_file.read_bytes())
        independent = unique_json(bounded(domain_file, 4096, domain_hash))
        failure(lambda: bounded(domain_file, 4096, "0" * 64), "input-sha256")
        failure(lambda: bounded(domain_file, 10), "input-size")
        failure(lambda: unique_json(b'{"x": 1, "x": 2}'), "duplicate-json-key")
        failure(lambda: unique_json(b'{"x": NaN}'), "invalid-json-constant")
        try:
            write_exclusive(domain_file, {})
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote sealed domain")

    passing = analyze(old, control_bytes, trace, independent, parent)
    assert passing["generated_only"] and passing["parent_stop_reproduced"]
    assert passing["e342_disposition_unchanged"] and not passing["raw_trace_exported"]
    assert not passing["clone_lineage_needed_for_node_attribution"]
    assert all(value for key, value in passing.items() if key.startswith(("all_", "original_node_")))
    assert all(key not in passing for key in ("source_graph_id", "executable_graph_id", "trace_sha256"))

    alternate = deepcopy(independent)
    alternate["executable_graph_id"] = 11
    failure(lambda: analyze(old, control_bytes, trace, alternate, parent), "independent-domain-disagrees")
    alternate_parent = {**parent, "reason": "different"}
    failure(lambda: analyze(old, control_bytes, trace, independent, alternate_parent), "parent-stop-record-disagrees")
    source_bytes = encode(source_rows).encode()
    failure(lambda: analyze(old, control_bytes, source_bytes, domain_from_construction(source_bytes, old), parent),
            "parent-stop-not-reproduced")
    failure(lambda: domain_from_construction(trace + b"ids\t11\t13\t101\t211\n", old),
            "construction-row-order")
    failure(lambda: domain_from_construction(trace.replace(b"ids\t11\t13", b"ids\t13\t13"), old),
            "construction-domains")

    def kernel(panel, index):
        return [row for row in panel if row[0] == "kernel"][index]

    def direct_copy(panel, index):
        return [row for row in panel if row[0] == "copy" and row[-1] == "d2d"][index]

    def verified_mutation(edit, expected):
        panel = deepcopy(rows)
        edit(panel)
        value = encode(panel).encode()
        local_domain = domain_from_construction(value, old)
        report = analyze(old, control_bytes, value, local_domain, parent)
        for key, state in expected.items():
            assert report[key] is state, key
        assert report["parent_stop_reproduced"]
        assert report["all_remaining_original_checks_exact"] is not True

    verified_mutation(lambda x: kernel(x, 15).__setitem__(2, 11), {
        "all_sixteen_executable_graph_ids": False, "all_sixteen_original_source_node_ids": True,
        "all_remaining_original_checks_exact": None,
    })
    verified_mutation(lambda x: kernel(x, 15).__setitem__(3, 911), {
        "all_sixteen_executable_graph_ids": True, "all_sixteen_original_source_node_ids": False,
        "clone_lineage_needed_for_node_attribution": True, "all_kernel_launch_links": True,
        "all_external_d2d_copy_structure_and_links": True, "all_external_d2d_staging_elapsed_order": True,
        "all_linked_kernel_pairs_elapsed_order": True, "original_node_a_to_b_elapsed_order": None,
    })
    verified_mutation(lambda x: kernel(x, 1).__setitem__(3, 101), {"all_sixteen_original_source_node_ids": False})
    verified_mutation(lambda x: x.remove(kernel(x, 15)), {
        "all_sixteen_executable_graph_ids": False, "all_kernel_launch_links": False,
        "all_external_d2d_copy_structure_and_links": None,
    })
    verified_mutation(lambda x: kernel(x, 15).__setitem__(1, 22), {
        "all_callback_activity_links": True, "all_kernel_launch_links": False,
    })
    verified_mutation(lambda x: kernel(x, 1).__setitem__(4, 1069), {
        "all_linked_kernel_pairs_elapsed_order": False, "all_external_d2d_copy_structure_and_links": True,
        "all_external_d2d_staging_elapsed_order": False,
    })
    verified_mutation(lambda x: direct_copy(x, 2).__setitem__(2, 105), {
        "all_external_d2d_copy_structure_and_links": False, "all_external_d2d_staging_elapsed_order": None,
    })
    verified_mutation(lambda x: direct_copy(x, 1).__setitem__(6, 1057), {
        "all_external_d2d_copy_structure_and_links": True, "all_external_d2d_staging_elapsed_order": False,
    })
    verified_mutation(lambda x: kernel(x, 1).__setitem__(6, 24), {
        "all_sixteen_original_source_node_ids": True, "original_node_a_to_b_elapsed_order": True,
        "all_remaining_original_checks_exact": False,
    })
    with TemporaryDirectory() as temporary:
        private = Path(temporary)
        for name, data in (("control.tsv", control_bytes), ("trace.tsv", trace), ("parent.json", expected_stop)):
            (private / name).write_bytes(data)
        cli = [sys.executable, "-B", str(Path(__file__).with_name("verify_e358.py")),
               "--original-stage", str(stage), "--trace", str(private / "trace.tsv"),
               "--trace-sha256", digest(trace)]
        domain_path = private / "domain.json"
        safe_path = private / "safe.json"
        result = subprocess.run(cli + ["seal-domain", "--output", str(domain_path)],
                                check=True, capture_output=True)
        assert result.stdout == result.stderr == b""
        args = ["verify", "--control", str(private / "control.tsv"),
                "--control-sha256", digest(control_bytes), "--domain", str(domain_path),
                "--domain-sha256", digest(domain_path.read_bytes()), "--parent-stop", str(private / "parent.json"),
                "--output", str(safe_path)]
        result = subprocess.run(cli + args, check=True, capture_output=True)
        assert result.stdout == result.stderr == b""
        assert unique_json(safe_path.read_bytes()) == passing
        result = subprocess.run(cli + args, check=False, capture_output=True)
        assert result.returncode == 2 and result.stdout == b""
    assert PARENT_STOP == parent["reason"]
    assert encode(rows).encode() == trace and encode(source_rows).encode() == source_bytes
    print("E358 generated fixtures passed: exact positive, nine wire mutations, ten seal and parent checks, and sealed CLI replay.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

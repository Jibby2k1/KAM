"""Independent E366 positive and adversarial wire controls, with no CUDA or real trace."""
from copy import deepcopy
from pathlib import Path
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory
import json

from verify_e342 import Stop
from verify_e366 import contrast, decode


def make(lane, runtime_link=False):
    rows = [
        ["lane", lane], ["mode", "trace", 26], ["device", "NVIDIA L4", 12080, 48],
        ["venue", 8, 9], ["ids", 11, 13, 101, 211], ["shape", 2, 1, 24, 1, 128, 24576, 512],
        ["endpoint", 8, 25088, "f9424ef0515b867c"], ["loss", 0, 0, 2],
        ["runtime", 12, 800, 80, 90, 0], ["copy", 801, 800, 0, 0, 210, 220, 512, 1, 8, 9, "other"],
    ]
    for i in range(8):
        start = 1000 * (i + 1)
        first = 3 * i + 1
        rows.append(["replay", i, first, first + 1, first + 2])
        for offset in range(3):
            op = first + offset
            domain = "runtime" if offset == 2 else lane
            name = "cudaGraphLaunch_ptsz_v10000" if offset == 2 else (
                "cuMemcpyDtoDAsync_v2" if lane == "driver" else "cudaMemcpyAsync_v3020")
            corr = op + (100 if domain == "runtime" else 200)
            api_code = (50 if offset == 2 else 61) if domain == "runtime" else 81
            rows += [
                [domain, api_code, corr, start + offset, start + offset + 1, 0],
                ["external", op, corr],
                ["callback", domain, op, api_code, corr, 0, 1, 0, name],
                ["callback", domain, op, api_code, corr, 1, 1, 0, name],
            ]
            if offset == 2:
                graph_driver_corr = op + 300
                rows += [
                    ["external", op, graph_driver_corr],
                    ["driver", 71, graph_driver_corr, start + offset, start + offset + 1, 0],
                    ["kernel", corr, 13, 501, start + 60, start + 65, 24, 1, 1, 128, 1, 1, 8, 9,
                     "e323_same_symbol"],
                    ["kernel", graph_driver_corr, 13, 711, start + 65, start + 75, 1, 1, 1, 128, 1, 1, 8, 9,
                     "e323_same_symbol"],
                ]
                continue
            # E365-like control uses a scoped number available only in the runtime API table.
            driver_field_corr = corr if lane == "driver" or not runtime_link else 0
            runtime_field_corr = corr if lane == "runtime" and runtime_link else 0
            size = (24576, 512)[offset]
            rows.append(["copy", driver_field_corr, runtime_field_corr, 0, 0,
                         start + 20 + offset * 10, start + 25 + offset * 10, size, 1, 8, 9, "d2d"])
    return rows


def wire(rows):
    return "".join("\t".join(str(x) for x in row) + "\n" for row in rows).encode()


def compute(runtime, driver):
    return contrast(decode(wire(runtime), "runtime"), decode(wire(driver), "driver"))


def get(rows, kind, count=0, predicate=lambda row: True):
    return [r for r in rows if r[0] == kind and predicate(r)][count]


def check_generated():
    runtime, driver = make("runtime"), make("driver")
    result = compute(runtime, driver)
    assert result["status"] == "complete" and result["explicit_driver_resolves_runtime_link_gap"]
    assert result["runtime"]["exact_driver_callback_API_device_links"] == 0
    assert result["driver"]["exact_driver_callback_API_device_links"] == 16
    assert result["driver"]["device_runtime_corr_zero_count"] == 16
    assert result["runtime"]["physical_staging_order_after_identity"] is None
    for lane in ("runtime", "driver"):
        assert result[lane]["launch_callbacks_linked"] == 8
        assert result[lane]["exact_kernel_launch_pairs"] == 8
        assert not result[lane]["all_graph_activity_original_source_node_ids"]
    both = compute(make("runtime", runtime_link=True), driver)
    assert both["status"] == "complete" and not both["explicit_driver_resolves_runtime_link_gap"]
    assert both["runtime"]["exact_runtime_callback_API_device_links"] == 16

    traced_runtime = make("runtime")
    for row in [record for record in traced_runtime if record[0] == "copy" and record[-1] == "d2d"]:
        op = row[1] - 100
        corr = op + 200
        row[1] = corr
        traced_runtime += [["external", op, corr], ["driver", 81, corr, 1, 2, 0],
                           ["callback", "driver", op, 81, corr, 0, 1, 0, "cuMemcpyAsync"],
                           ["callback", "driver", op, 81, corr, 1, 1, 0, "cuMemcpyAsync"]]
    both_typed = compute(traced_runtime, driver)
    assert both_typed["runtime"]["exact_driver_callback_API_device_links"] == 16
    assert both_typed["status"] == "complete" and not both_typed["explicit_driver_resolves_runtime_link_gap"]

    d2d = lambda row: row[-1] == "d2d"
    driver_callback = lambda row: row[1] == "driver"
    launch_callback = lambda row: row[2] == 3
    driver_op = lambda row: row[2] == 201
    negatives = (
        (lambda r: get(r, "copy", 0, d2d).__setitem__(1, 901), "exact_driver_callback_API_device_links", 15),
        (lambda r: get(r, "copy", 0, d2d).__setitem__(1, 202), "copy_wrong_size_for_scope_count", 1),
        (lambda r: get(r, "copy", 2, d2d).__setitem__(1, 201), "copy_duplicate_scope_count", 1),
        (lambda r: get(r, "copy", 0, d2d).__setitem__(2, 4294967295), "device_runtime_corr_zero_count", 15),
        (lambda r: get(r, "copy", 0, d2d).__setitem__(3, 13), "D2D_sizes_and_counts_exact", False),
        (lambda r: get(r, "copy", 0, d2d).__setitem__(8, 2), "D2D_sizes_and_counts_exact", False),
        (lambda r: get(r, "copy", 0, d2d).__setitem__(10, 7), "all_D2D_stream_and_context_match_typed_getters", False),
        (lambda r: get(r, "copy", 0, d2d).__setitem__(9, 7), "all_D2D_stream_and_context_match_typed_getters", False),
        (lambda r: get(r, "copy", 0, d2d).__setitem__(6, 1031), "physical_staging_order_after_identity", False),
        (lambda r: get(r, "kernel", 7).__setitem__(2, 11), "all_graph_activity_executable_ids", False),
        (lambda r: get(r, "kernel", 7).__setitem__(1, 902), "exact_kernel_launch_pairs", 7),
        (lambda r: r.remove(get(r, "callback", 1, driver_callback)), "driver_copy_callback_API_scopes", 15),
        (lambda r: r.remove(get(r, "callback", 1, launch_callback)), "launch_callbacks_linked", 7),
        (lambda r: get(r, "callback", 1, driver_callback).__setitem__(6, 0), "driver_copy_callback_API_scopes", 15),
        (lambda r: get(r, "callback", 1, driver_callback).__setitem__(7, 1), "driver_copy_callback_API_scopes", 15),
        (lambda r: get(r, "driver", 0, driver_op).__setitem__(1, 82), "driver_copy_callback_API_scopes", 15),
        (lambda r: get(r, "driver", 0, driver_op).__setitem__(5, 1), "driver_copy_callback_API_scopes", 15),
    )
    for alter, field, value in negatives:
        corrupted = deepcopy(driver)
        alter(corrupted)
        failed = compute(runtime, corrupted)
        assert failed["status"] == "registered-generated-gate-missed"
        assert failed["driver"][field] == value, (field, failed["driver"][field], value)

    duplicate = deepcopy(driver)
    duplicate.append(deepcopy(get(duplicate, "callback")))
    try:
        compute(runtime, duplicate)
    except Stop as failure:
        assert str(failure) == "duplicate-callback-site"
    else:
        raise AssertionError("duplicate callback site accepted")

    wrong_explicit_api = deepcopy(driver)
    for row in wrong_explicit_api:
        if row[0] == "callback" and row[1] == "driver":
            row[-1] = "cuMemcpyAsync"
    wrong = compute(runtime, wrong_explicit_api)
    assert wrong["driver"]["driver_copy_callback_API_scopes"] == 0
    assert not wrong["explicit_driver_exact_link_gate"]

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "runtime.tsv").write_bytes(wire(runtime))
        (folder / "driver.tsv").write_bytes(wire(driver))
        call = run([executable, "-B", str(Path(__file__).with_name("verify_e366.py")),
                    "--runtime", str(folder / "runtime.tsv"), "--driver", str(folder / "driver.tsv"),
                    "--output", str(folder / "safe.json")], check=True, capture_output=True)
        assert call.stdout == call.stderr == b""
        assert json.loads((folder / "safe.json").read_text()) == result
        assert (folder / "safe.json").stat().st_mode & 0o777 == 0o600
    print(f"E366 offline fixture passed: three contrast controls, {len(negatives)} structural failures,"
          " duplicate-site rejection and owner-only CLI aggregate.")


if __name__ == "__main__":
    check_generated()

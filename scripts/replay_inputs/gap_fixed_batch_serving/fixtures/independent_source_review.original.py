"""Generated-only review of the pinned E226 grader's scope and failure guards."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

import numpy as np

from common import write
from grade_e226 import MODES, STUDY, agreement, array_shapes, authenticate_serving, call_rows, timing_summary
from prepare_assignment import ROLE_SOURCE_PIN
from serving_geometry import decisions

STAGE = Path("/private/tmp/kam-dec01/gap_serving_latency_e226")


def demand(condition, message):
    if not condition:
        raise AssertionError(message)


def rejected(thunk):
    try:
        thunk()
    except (ValueError, KeyError, FileNotFoundError):
        return True
    raise AssertionError("expected generated negative control to stop")


def workout(ids, mode, orders, offset):
    example = ([[2.0, 1.0], [1.0, 2.0]] if mode == "mirrored" else None)
    if example is None:
        raw = [[2.0, 1.0] if orders[i] == 0 else [1.0, 2.0] for i in ids]
    else:
        raw = [z for _ in ids for z in example]
    out = decisions([(i, None) for i in ids], orders, mode, raw, offset)
    return {"timing": [{"host_s": .25, "prefill_s": .125}] * 3, "predictions": out}


def terminal_fixture(scratch):
    src = {"rows": 9, "width_buckets": {"64": 18}}
    dirs = [0, 1] * 4 + [0]
    b = .25
    fake = {"assignment": "5" * 64, "offset": "4" * 64, "model": "6" * 64}
    runtime = {"gpu": "generated", "torch": "not run", "transformers": "not run", "tokenizers": "not run"}
    tag = "0-untouched-pretrained"
    sha = write(scratch / "generated-admission.json",
                {"study": STUDY, "tag": tag, "go": True, "strict_repeat_parity": True, "wire_opened": False,
                 "projection_seconds": 100, "memory": {"reserved": 20, "allocated": 15},
                 "source_receipt_sha256": ROLE_SOURCE_PIN})
    blocks = {}
    for width in (1, 8):
        grouped = [list(range(begin, min(begin + width, 9))) for begin in range(0, 9, width)]
        blocks[str(width)] = {"work_units": [
            {"width": 64, "items": len(ids), "paths": {mode: workout(ids, mode, dirs, b) for mode in MODES}} for ids in grouped],
            "separate_generated_incremental_bytes": {"single": 5, "mirrored": 9}}
    envelope = {"study": STUDY, "tag": tag, "role": "held", "source_receipt_sha256": ROLE_SOURCE_PIN,
                "adapter_sha256": fake["model"], "offset_sha256": fake["offset"], "assignment_sha256": fake["assignment"],
                "runtime": runtime, "admission_sha256": sha, "repeats": 3, "batches": blocks}
    term_shape = {"study": STUDY, "tag": tag, "status": "sealed-complete", "source_labels_seen": False,
                  "elapsed_seconds": 10.0}

    def inner(parent, term, out, test=None):
        parent.mkdir()
        (parent / "generated-admission.json").write_bytes((scratch / "generated-admission.json").read_bytes())
        receipt = write(parent / "private-frozen-batched-scores.json", out)
        terminal = parent / "terminal.json"
        stamp = write(terminal, {**term, "private_receipt_sha256": receipt})
        if test == "raw_file_tampering":
            with (parent / "private-frozen-batched-scores.json").open("ab") as f:
                f.write(b" ")
        return authenticate_serving(tag, {"sha256": stamp, "path": terminal}, src, dirs, fake["assignment"],
                                    fake["offset"], b, {"adapter_sha256": fake["model"]}, {"runtime": runtime})

    result = inner(scratch / "valid", term_shape, envelope)
    demand(result["8"][0] == [(64, 8), (64, 1)], "legal B8 final tail or shape pairing fails")
    failed = {}
    failed["terminal_incomplete"] = rejected(lambda: inner(scratch / "incomplete", dict(term_shape, status="held-blind-stop"), envelope))
    failed["terminal_has_source_labels"] = rejected(lambda: inner(scratch / "labels", dict(term_shape, source_labels_seen=True), envelope))
    failed["true_status_wrong_checkpoint"] = rejected(lambda: inner(scratch / "wrong-tag", dict(term_shape, tag="foreign-arm"), envelope))
    failed["terminal_elapsed_cap"] = rejected(lambda: inner(scratch / "excess", dict(term_shape, elapsed_seconds=721), envelope))
    failed["hashed_raw_tamper"] = rejected(lambda: inner(scratch / "tamper", term_shape, envelope, "raw_file_tampering"))
    failed["wrong_offset"] = rejected(lambda: inner(scratch / "offset-changed", term_shape, dict(envelope, offset_sha256="7" * 64)))
    duplicated = deepcopy(envelope)
    corrupt_trace = duplicated["batches"]["8"]["work_units"][1]["paths"]["single"]["predictions"]
    _, score, raw = corrupt_trace[0]
    corrupt_trace[0] = (0, score, raw)
    failed["different_paired_logical_requests"] = rejected(lambda: inner(scratch / "duplicated", term_shape, duplicated))
    failed["historical_classwise_identical"] = agreement(
        np.array([1.0, -1.0]), np.array([1.0, -1.0]), np.zeros((2, 1, 2)), np.zeros((2, 1, 2))
    )["max_classwise_nll_shift"] == 0.0

    # The existing validator treats each group size within the cap as legal.
    # The frozen producer's work_units construction is stronger than this.
    bad_chunks = [{"items": n, "width": 64, "paths": dict.fromkeys(MODES, None)} for n in (4, 5)]
    tail_rechunk_passed = array_shapes(src, bad_chunks, 8) == [(64, 4), (64, 5)]
    bad_timing = workout([0], "single", dirs, b)
    bad_timing["timing"][0] = {"host_s": 0.01, "prefill_s": 1.0}
    inverted_passed = call_rows(bad_timing, 10, dirs, "single", 1, b)[3][0].tolist() == [.01, 1.0]
    return failed, tail_rechunk_passed, inverted_passed


def stats_fixture():
    host = np.asarray([[[.100, .08]] * 3, [[.001, .0009]] * 3])
    route = [{"single": {"times": host}, "mirrored": {"times": host * 2}}] * 7
    out = timing_summary(route, 9, np.tile(np.arange(2), (32, 1)))["host"]
    p = out["single_ms_p50_p95"][0]
    demand(np.isclose(p, 50.5) and np.isclose(out["single_pooled_examples_per_second"], 9 / .101),
           "reported unit or rate accounting differs")
    demand(out["paired_saving_conditional_95"] == [0.5, 0.5], "generated matched ratio differs")
    request_weighted = float(np.median([100.0] * 8 + [1.0]))
    plus_minus = workout([0], "single", [0], 0.0)["predictions"]
    za = decisions([(0, None)], [0], "single", [[0.0, 1.0]], 0.0)
    zb = decisions([(0, None)], [0], "single", [[-0.0, 1.0]], 0.0)
    demand(bool(plus_minus) and za == zb and np.signbit(zb[0][2][0][0]), "signed-zero witness changed")
    return {"synthetic_batch_p50_ms": p, "synthetic_request_weighted_p50_ms": request_weighted,
            "logical_examples_per_second": out["single_pooled_examples_per_second"],
            "signed_zero_native_lists_accepted_equal": True}


def index_fixture(scratch):
    plan = scratch / "plan.json"
    rows = [[i, "fixture", "branch"] for i in range(7)]
    plan.write_text(json.dumps({"checkpoints": rows}))
    root = scratch / "root"
    root.mkdir()
    for i, row in enumerate(rows):
        run = root / f"run-{i}"
        run.mkdir()
        (run / "terminal.json").write_text(json.dumps({"study": STUDY, "source_labels_seen": False,
                                                       "status": "sealed-complete", "tag": "-".join(map(str, row))}))
    command = [sys.executable, "-B", str(STAGE / "terminal_index_e226.py"),
               "--plan", str(plan), "--run-parent", str(root), "--output"]
    valid = subprocess.run([*command, str(scratch / "index.json")], capture_output=True)
    ok = valid.returncode == 0
    danger = root / "run-extra"
    danger.mkdir()
    from shutil import copyfile
    copyfile(root / "run-0/terminal.json", danger / "terminal.json")
    duplicate = subprocess.run([*command, str(scratch / "invalid.json")], capture_output=True)
    demand(ok and duplicate.returncode != 0 and not (scratch / "invalid.json").exists(), "terminal index roster admission differs")
    return True


if __name__ == "__main__":
    with TemporaryDirectory(prefix="e226-review-") as name:
        root = Path(name)
        term = root / "term"
        idx = root / "index"
        term.mkdir()
        idx.mkdir()
        failed, bad_shape, bad_time = terminal_fixture(term)
        report = {"generated_only": True, "intended_stops": failed, "index_duplicate_rejected": index_fixture(idx),
                  "after_freeze_validation_gaps": {"graded_tail_split_not_independently_enforced": bad_shape,
                                                   "inverted_host_prefill_admitted": bad_time},
                  "timing_units": stats_fixture()}
    print(json.dumps(report, sort_keys=True, indent=2))

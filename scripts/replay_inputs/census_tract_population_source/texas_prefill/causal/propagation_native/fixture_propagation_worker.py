#!/usr/bin/env python3
"""Invented bidder-free transpositions and one full native propagation case."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import torch

from fixture_transport_corners import Model, assert_raises
from propagation_wire import WIRE_STUDY, shard_cases, support_cases, validate_wire
from run_propagation import CHOICES, RECEIPT_NAME, TAPE_NAME, NativeReader, load_native, publish, run_case
from wire_contract import BOS, CHAT, PREFIX


def opaque(*fields):
    return sha256(repr(fields).encode()).hexdigest()


def generated_wire():
    rows, cases = [], []
    assignments = tuple(permutations((5, 6, 7)))
    for county in range(24):
        family = opaque("family", county)
        target, foil = county % 4, (county + 1) % 4
        physical = [target] + [j for j in range(4) if j not in (target, foil)]
        spans = [[2+2*j, 4+2*j] for j in range(4)]
        values = [[j, j+1] for j, _ in spans]
        base = [BOS, 2+county] + [20, 9]*4 + [4, 3, 2, 15, 16] + [17]*(county % 3) + [*CHAT, *PREFIX]
        menu, prefix, colon = len(base)-8, len(base)-2, len(base)-1
        edges = []
        for menu_order in range(6):
            order_ids = []
            for assignment in assignments:
                words = base.copy()
                words[menu] = 30+menu_order
                for slot, value in zip(physical, assignment, strict=True):
                    words[values[slot][0]] = value
                identity = opaque("view", county, menu_order, assignment)
                order_ids.append(identity)
                rows.append({"id": identity, "case_id": family, "input_ids": words})
            for i, j in combinations(range(6), 2):
                changed = sorted(slot for k, slot in enumerate(physical) if assignments[i][k] != assignments[j][k])
                if len(changed) == 2:
                    left, right = sorted((order_ids[i], order_ids[j]))
                    edges.append({"id": opaque("edge", county, left, right), "left": left, "right": right,
                                  "kind": "target_swap" if target in changed else "equal_target_swap",
                                  "changed_rows": changed})
        cases.append({"id": family, "target_row": target, "row_spans": spans, "value_spans": values,
                      "preoption_index": 11, "answer_prefix_start": prefix, "answer_readout_index": colon,
                      "pairs": edges, "late_sites": {"answer_prefix_colon": colon, "last_menu_token": menu}})
    return {"study": WIRE_STUDY, "rows": rows, "cases": cases}


def verify_roster():
    payload = generated_wire()
    cases = validate_wire(payload)
    shard_groups = [shard_cases(cases, index) for index in range(3)]
    assert len({case.id for shard in shard_groups for case in shard}) == 24
    for shard in shard_groups:
        assert len(shard) == 8 and Counter(case.native.target_row for case in shard) == dict.fromkeys(range(4), 2)
        assert sum(len(case.native.views) for case in shard) == 288
        assert Counter(edge.kind for case in shard for edge in case.native.edges) == dict(target_swap=288, equal_target_swap=144)
        assert len(support_cases(shard)[0]) == 2
    assert shard_groups == [shard_cases(cases[::-1], index) for index in range(3)]
    wrong = deepcopy(payload)
    wrong["rows"][0]["answer_token_id"] = 362
    assert_raises(lambda: validate_wire(wrong), "owner or label")
    wrong = deepcopy(payload)
    wrong["cases"][0]["late_sites"]["last_menu_token"] -= 1
    assert_raises(lambda: validate_wire(wrong), "final fixed menu token")
    wrong = deepcopy(payload)
    del wrong["cases"][0]["late_sites"]
    assert_raises(lambda: validate_wire(wrong), "nominated physical sites")
    wrong = deepcopy(payload)
    wrong["rows"][0]["input_ids"][-8] += 111
    assert_raises(lambda: validate_wire(wrong), "six same-menu")
    return shard_groups[0][0]


def verify_worker(native, case):
    model = Model(native.VOCABULARY).eval().requires_grad_(False)
    reader = NativeReader(model, native, device="cpu", mixed_precision=nullcontext, max_calls=1160, max_heads=2)
    row, counts = run_case(case, reader, {8: model.model.block8, 16: model.model.block16}, hidden=4, support=True)
    assert row["forward_count"] == reader.calls == 1160
    assert counts["full_early_copy"] == 180 and counts["full_stock_copy"] == 36 and counts["crossed_reads"] == 720
    assert tuple(counts[key] for key in ("support_plain_stock", "support_early_self", "support_late_self", "support_head")) == (2,2,4,2)
    assert 0 <= counts["zero_site_checks"] <= 360 and reader.heads == 2
    assert len(row["stock"]) == 36 and len(row["edges"]) == 54
    assert tuple(item["id"] for item in row["stock"]) == tuple(sorted(case.native.views))
    assert tuple(item["id"] for item in row["edges"]) == tuple(sorted(edge.id for edge in case.native.edges))
    for item in row["edges"]:
        for lanes in item["hosts"].values():
            assert set(lanes) in ({"target", "changed_nontarget"}, {"equal_target_pair"})
            for lane in lanes.values():
                assert lane["early_geometry"]["outside_exact"] and lane["early_geometry"]["issued_exact"]
                for info in lane["sites"].values():
                    assert set(info["corners"]) == {"00", "10", "01", "11"}
                    for score in info["corners"].values():
                        assert len(score["choice_logits"]) == len(CHOICES)
                        assert type(score["top1_token_id"]) is int
    assert_raises(lambda: reader([BOS]), "cap exceeded")
    assert_raises(lambda: reader.reproject(torch.zeros((1,4), dtype=torch.bfloat16)), "cap exceeded")

    with TemporaryDirectory() as directory:
        output = Path(directory) / "generated-result"
        pin = publish(native, output, {"fixture": True}, [row])
        tape = output / TAPE_NAME
        receipt = output / RECEIPT_NAME
        assert stat.S_IMODE(output.stat().st_mode) == 0o700
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (tape, receipt))
        assert sha256(receipt.read_bytes()).hexdigest() == pin
        assert json.loads(receipt.read_text())["score_tape_sha256"] == sha256(tape.read_bytes()).hexdigest()
        assert "records" not in json.loads(receipt.read_text())
        assert json.loads(tape.read_text())["records"][0] == row
        assert_raises(lambda: publish(native, output, {"fixture": True}, [row]), "already exists")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_worker(load_native(args.native), verify_roster())
    print("invented Texas propagation worker passed matched 3-shard roster, 1,160 B1, two head checks and protected output sealing")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify generated transport, roster, fidelity and blind-only sealing."""

from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from fixture_cube import verify_hybrids
from fixture_propagation_worker import generated_wire
from fixture_transport_corners import Model, assert_raises
from propagation_wire import shard_cases
from run_georgia import (CORNERS, RECEIPT_NAME, TAPE_NAME, TAPE_STUDY, WIRE_STUDY, WORKER_STUDY,
                         publish, run_case, validate_georgia_wire)
from run_propagation import NativeReader, load_native


def verify_county(native):
    payload = generated_wire()
    assert_raises(lambda: validate_georgia_wire(payload), "independent Georgia wire required")
    cases = validate_georgia_wire(payload | {"study": WIRE_STUDY})
    groups = [shard_cases(cases, shard) for shard in range(3)]
    assert len({case.id for group in groups for case in group}) == 24
    assert all(sorted(case.native.target_row for case in group) == [0, 0, 1, 1, 2, 2, 3, 3] for group in groups)
    model = Model(native.VOCABULARY).eval().requires_grad_(False)
    modules = {8: model.model.block8, 16: model.model.block16}
    reader = NativeReader(model, native, device="cpu", mixed_precision=nullcontext, max_calls=1232, max_heads=2)
    row, counts = run_case(cases[0], reader, modules, hidden=4, support=True)
    assert reader.calls == row["forward_count"] == 1232 and reader.heads == 2
    assert counts == {
        "stock_copy": 36, "early_trajectory": 144, "full_edit_copy": 144, "cube_reads": 864,
        "support_plain_stock": 2, "support_early_self": 2, "support_late_self": 4, "support_head": 2,
        "zero_colon_checks": 72, "zero_prompt_checks": 72, "zero_bridge_checks": 144,
    }
    assert len(row["stock"]) == len(row["edges"]) == 36
    for edge in row["edges"]:
        assert set(edge["hosts"]) == {"left", "right"}
        for lanes in edge["hosts"].values():
            assert set(lanes) == {"target", "changed_nontarget"}
            for lane in lanes.values():
                assert tuple(lane["cube"]["corners"]) == CORNERS

    with TemporaryDirectory() as directory:
        output = Path(directory) / "generated-cube"
        pin = publish(native, output, {"fixture": True}, [row])
        receipt = json.loads(native.signed(output / RECEIPT_NAME, pin, owner_private=True))
        assert receipt["study"] == WORKER_STUDY and "records" not in receipt
        tape = json.loads(native.signed(output / TAPE_NAME, receipt["score_tape_sha256"], owner_private=True))
        assert tape["study"] == TAPE_STUDY and tape["records"] == [row]
        assert_raises(lambda: publish(native, output, {"fixture": True}, [row]), "already exists")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    torch.set_num_threads(1)
    native = load_native(parser.parse_args().native)
    verify_hybrids(native)
    verify_county(native)
    print("Georgia generated blind cube fidelity passed")

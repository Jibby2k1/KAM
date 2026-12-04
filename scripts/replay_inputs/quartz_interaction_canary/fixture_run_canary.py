"""Exercise the label-free worker on invented token arrays and projected logits."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import run_canary as worker


def fail(call, expected):
    try:
        call()
    except ValueError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError("changed worker input or score was accepted")


def synthetic_wire(tokenizer_pin=worker.TOKENIZER_PIN, config_pin=worker.CONFIG_PIN):
    def prompts(family, rule, scenario, arm):
        visible = [family + 100, arm + 200]
        if arm != 1:
            visible.append(rule + 300)
        if arm != 2:
            visible.append(scenario + 400)
        return [[*worker.USER_PREFIX, *visible, 500 + mirror, *worker.ASSISTANT_SUFFIX] for mirror in range(2)]

    rows = [{"id": f"{4 * family + 2 * rule + scenario + 1:064x}",
             "presentations": {arm: prompts(family, rule, scenario, index) for index, arm in enumerate(worker.ARMS)}}
            for family in range(24) for rule in range(2) for scenario in range(2)]
    return {"study": worker.WIRE_STUDY, "option_tokens": worker.OPTION_TOKENS.copy(), "rows": rows,
            "pins": {"protocol_sha256": worker.PROTOCOL_SHA256, "tokenizer_sha256": tokenizer_pin,
                     "tokenizer_config_sha256": config_pin, "renderer_sha256": "1" * 64,
                     "family_inventory_sha256": "2" * 64}}


def check_wire(wire):
    assert worker.validate_wire(wire) is wire
    rows = wire["rows"]
    assert sum(len(pair) for row in rows for pair in row["presentations"].values()) == 768
    assert rows[0]["presentations"]["scenario_only"] == rows[2]["presentations"]["scenario_only"]
    assert rows[0]["presentations"]["rule_only"] == rows[1]["presentations"]["rule_only"]
    assert rows[0]["presentations"]["full"] != rows[2]["presentations"]["full"]

    bad = deepcopy(wire)
    bad["rows"][0]["expected"] = 0
    fail(lambda: worker.validate_wire(bad), "unexpected fields")
    bad = deepcopy(wire)
    bad["rows"][1]["id"] = bad["rows"][0]["id"]
    fail(lambda: worker.validate_wire(bad), "duplicated")
    bad = deepcopy(wire)
    bad["rows"][0]["presentations"]["full"][1].insert(-5, 87)
    fail(lambda: worker.validate_wire(bad), "equal-width")
    bad = deepcopy(wire)
    bad["rows"][0]["presentations"]["full"][0][-1] = 12
    fail(lambda: worker.validate_wire(bad), "chat boundary")
    bad = deepcopy(wire)
    bad["rows"][0]["presentations"]["full"][0][5] = 128004
    fail(lambda: worker.validate_wire(bad), "unpadded")
    bad = deepcopy(wire)
    bad["rows"][0]["presentations"]["full"][0][5] = False
    fail(lambda: worker.validate_wire(bad), "chat boundary")
    bad = deepcopy(wire)
    bad["rows"].pop()
    fail(lambda: worker.validate_wire(bad), "roster size")
    fail(lambda: json.loads('{"option_tokens": [], "option_tokens": [32, 33]}',
                            object_pairs_hook=worker.unique_json_fields), "duplicate JSON")


def check_order(wire):
    scores = torch.tensor([[1., 4.], [8., 3.]], dtype=torch.float32)
    assert worker.ordered_margins(scores) == [3., -5.]
    fail(lambda: worker.ordered_margins(scores.bfloat16()), "finite float32")
    fail(lambda: worker.ordered_margins(scores.flatten()), "A/B column order")
    fail(lambda: worker.ordered_margins(torch.full_like(scores, float("nan"))), "finite float32")
    max_float = torch.finfo(torch.float32).max
    fail(lambda: worker.ordered_margins(scores.new_tensor([[max_float, -max_float], [0., 0.]])), "nonfinite")

    counts = Counter()
    call_order = []

    def read(pair):
        arm = pair[0][6] - 200
        call_order.append(arm)
        counts[arm] += 1
        assert pair[0][-6] == 500 and pair[1][-6] == 501
        offset = pair[0][5] - 100 + 2 * arm
        return worker.ordered_margins(scores + scores.new_tensor([[0., offset], [offset, 0.]]))

    result = worker.score_rows(wire["rows"], read)
    assert len(result) == 96 and counts == {0: 96, 1: 96, 2: 96, 3: 96}
    assert call_order == list(range(4)) * 96
    assert [row["id"] for row in result] == [row["id"] for row in wire["rows"]]
    assert result[0] == {"id": "1".zfill(64), "margins": {"full": [3., -5.], "scenario_only": [5., -7.],
                                                         "rule_only": [7., -9.], "full_nuisance": [9., -11.]}}
    fail(lambda: worker.score_rows(wire["rows"], lambda pair: [0., float("inf")]), "finite raw")
    fail(lambda: worker.score_rows(wire["rows"], lambda pair: [True, -1.]), "finite raw")
    return result


def check_custody(records):
    with TemporaryDirectory(prefix="kam-generated-quartz-worker-") as parent:
        root = Path(parent)
        directory = root / "model"
        directory.mkdir()
        pinned = {"MODEL_RECEIPT": root / "model-sha256.txt", "TOKENIZER_PIN": directory / "tokenizer.json",
                  "CONFIG_PIN": directory / "tokenizer_config.json"}
        for name, path in pinned.items():
            path.write_text(f"invented {name}")
        digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in pinned.items()}
        wire = synthetic_wire(digests["TOKENIZER_PIN"], digests["CONFIG_PIN"])
        wire_path = root / "wire.private.json"
        wire_path.write_text(json.dumps(wire))
        wire_path.chmod(0o600)
        args = SimpleNamespace(wire=wire_path, wire_sha256=sha256(wire_path.read_bytes()).hexdigest(),
                               protocol=Path(__file__).with_name("PROSPECT.md"), protocol_sha256=worker.PROTOCOL_SHA256,
                               model_root=root, output=root / "scores.private.json")
        with patch.multiple(worker, **digests):
            assert worker.admit(args) == (wire, directory)
            fail(lambda: worker.admit(SimpleNamespace(**(vars(args) | {"protocol_sha256": "0" * 64}))), "precommitted")
            fail(lambda: worker.admit(SimpleNamespace(**(vars(args) | {"wire_sha256": "0" * 64}))), "digest changed")
            wire_path.chmod(0o644)
            fail(lambda: worker.admit(args), "owner-only")
            wire_path.chmod(0o600)
            worker.write_scores(args.output, args, wire, records, gpu="invented GPU", job="123")
            assert stat.S_IMODE(args.output.stat().st_mode) == 0o600
            result = json.loads(args.output.read_text())
            assert result == {"study": worker.SCORE_STUDY, "wire_sha256": args.wire_sha256,
                              "source_pins": wire["pins"], "protocol_sha256": worker.PROTOCOL_SHA256,
                              "model_receipt_sha256": digests["MODEL_RECEIPT"], "gpu": "invented GPU",
                              "job": "123", "records": records}
            fail(lambda: worker.admit(args), "new owner-only")
            try:
                worker.write_scores(args.output, args, wire, [], gpu="invented GPU", job="123")
            except FileExistsError:
                pass
            else:
                raise AssertionError("worker overwrote its owner-only raw tape")


if __name__ == "__main__":
    wire = synthetic_wire()
    check_wire(wire)
    check_custody(check_order(wire))
    print("Generated 768-presentation wire, displayed B-minus-A order, and private tape custody checks passed")

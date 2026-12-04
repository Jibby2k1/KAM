"""Generated tests for Quartz owner custody, thresholds, ties and paired reductions."""

from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import grade_canary as grader


def hash_value(value):
    return sha256(value.encode()).hexdigest()


def body_for(family, rule, scenario, arm, mirror):
    visible = {"full": (50 + rule, 60 + scenario),
               "scenario_only": (60 + scenario,),
               "rule_only": (50 + rule,),
               "full_nuisance": (50 + rule, 70, 60 + scenario)}
    return [*grader.CHAT_PREFIX, 3 + family, *visible[arm], 80 + mirror, *grader.CHAT_SUFFIX]


def build(model_pin):
    rows, scores, owner = [], [], []
    for family in range(grader.FAMILIES):
        for rule, scenario in grader.CORNERS:
            label = rule ^ scenario
            sign = 2 * label - 1
            ident = hash_value(f"generated-fixture-view-{family}-{rule}-{scenario}")
            scopes = {arm: [body_for(family, rule, scenario, arm, mirror) for mirror in (0, 1)]
                      for arm in grader.ARMS}
            scenario_margin = 2 * scenario - 1 if family else 0.
            rule_margin = 2 * rule - 1
            margins = {"full": [2 * sign, -2 * sign],
                       "scenario_only": [scenario_margin, -scenario_margin],
                       "rule_only": [rule_margin, rule_margin],
                       "full_nuisance": [2 * sign, -2 * sign] if family else [0., 0.]}
            rows.append({"id": ident, "presentations": scopes})
            owner.append({"id": ident, "family": hash_value(f"generated-fixture-family-{family}"),
                          "rule_index": rule, "scenario_index": scenario, "gold": label})
            scores.append({"id": ident, "margins": margins})
    order = list(range(grader.QUERIES))
    Random(900119).shuffle(order)
    pins = {name: hash_value(name) for name in grader.PIN_FIELDS}
    pins.update({"protocol_sha256": grader.PROTOCOL_PIN, "tokenizer_sha256": grader.TOKENIZER_PIN,
                 "tokenizer_config_sha256": grader.CONFIG_PIN})
    wire = {"study": grader.WIRE_STUDY, "pins": pins, "option_tokens": [32, 33], "rows": [rows[i] for i in order]}
    wire_pin = sha256(encode(wire)).hexdigest()
    raw = {"study": grader.WORKER_STUDY, "wire_sha256": wire_pin, "source_pins": pins,
           "protocol_sha256": grader.PROTOCOL_PIN, "model_receipt_sha256": model_pin,
           "gpu": "Generated fixture device", "job": "101", "records": [scores[i] for i in order]}
    key = {"study": grader.KEY_STUDY, "wire_sha256": wire_pin, "protocol_sha256": grader.PROTOCOL_PIN,
           "rows": [owner[i] for i in order]}
    provenance = {"wire_sha256": wire_pin, "model_receipt_sha256": model_pin}
    return wire, raw, key, provenance


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def write(path, content):
    path.write_bytes(content)
    path.chmod(0o600)
    return sha256(content).hexdigest()


def assert_reject(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("the grader accepted inconsistent fixture authority")


def find_row(raw, family, corner):
    ident = hash_value(f"generated-fixture-view-{family}-{corner[0]}-{corner[1]}")
    return next(row for row in raw["records"] if row["id"] == ident)


def fail_reverse(raw, family, corner):
    find_row(raw, family, corner)["margins"]["full"][1] = 0.


def restore_reverse(raw, family, corner):
    margins = find_row(raw, family, corner)["margins"]["full"]
    margins[1] = -margins[0]


def test_thresholds(wire, raw, key, provenance):
    boundary = deepcopy(raw)
    for family in range(12):
        fail_reverse(boundary, family, (0, 0))
    for family in (0, 1):
        fail_reverse(boundary, family, (0, 1))
    contains = grader.grade(wire, boundary, key, provenance)
    assert contains["scores"]["full"]["strict_families"]["correct"] == 12
    assert contains["scores"]["full"]["both_orders"]["correct"] == 82
    assert contains["decision"] == "canary_pass"

    too_few_queries = deepcopy(boundary)
    fail_reverse(too_few_queries, 2, (0, 1))
    query = grader.grade(wire, too_few_queries, key, provenance)
    assert query["scores"]["full"]["strict_families"]["correct"] == 12
    assert query["scores"]["full"]["both_orders"]["correct"] == 81 and query["decision"] == "canary_miss"

    too_few_families = deepcopy(boundary)
    fail_reverse(too_few_families, 12, (1, 1))
    restore_reverse(too_few_families, 0, (0, 1))
    family = grader.grade(wire, too_few_families, key, provenance)
    assert family["scores"]["full"]["strict_families"]["correct"] == 11
    assert family["scores"]["full"]["both_orders"]["correct"] == 82 and family["decision"] == "canary_miss"


def test_metrics(wire, raw, key, provenance):
    result = grader.grade(wire, raw, key, provenance)
    assert result["decision"] == "canary_pass"
    full = result["scores"]["full"]
    assert tuple(full[name]["correct"] for name in ("pooled", "ordinary", "reversed", "both_orders", "strict_families")) == (
        192, 96, 96, 96, 24)
    assert full["signed_four_corner_mean_logits"] == 2.
    scenario = result["scores"]["scenario_only"]
    assert (scenario["pooled"]["correct"], scenario["tied_presentations"], scenario["strict_families"]["correct"]) == (92, 8, 0)
    assert scenario["signed_four_corner_mean_logits"] == 0.
    rule = result["scores"]["rule_only"]
    assert rule["pooled"]["correct"] == 96 and rule["both_orders"]["correct"] == 0
    assert result["omission_checks"]["scenario_only"]["non_tied_accuracy"] == .5
    assert result["omission_checks"]["scenario_only"]["presentation_pairs"] == 96
    assert result["scores"]["full_nuisance"]["strict_families"]["correct"] == 23

    # Exactly one of 24 families lost its full correctness and two logits.
    # The synthetic HMAC-free handles determine its sealed position.
    family_ids = sorted({row["family"] for row in key["rows"]})
    lost = family_ids.index(hash_value("generated-fixture-family-0"))
    draws = np.random.Generator(np.random.PCG64(612743)).integers(24, size=(20_000, 24))
    expected_acc = np.quantile(-(draws == lost).mean(axis=1), (.025, .975))
    for field in ("pooled_accuracy", "both_order_accuracy", "strict_family_accuracy"):
        item = result["nuisance_minus_full"][field]
        assert item["mean"] == -1 / 24
        assert np.allclose(item["paired_pointwise_95_interval"], expected_acc)
    effect = result["nuisance_minus_full"]["signed_four_corner_mean_logits"]
    assert math.isclose(effect["mean"], -2 / 24)
    assert np.allclose(effect["paired_pointwise_95_interval"], 2 * expected_acc)
    assert all(row["id"] not in encode(result).decode() and row["family"] not in encode(result).decode()
               for row in key["rows"])

    tied = deepcopy(raw)
    for row in tied["records"]:
        row["margins"]["rule_only"] = [0., 0.]
    all_tie = grader.grade(wire, tied, key, provenance)
    assert all_tie["decision"] == "canary_pass"
    assert all_tie["scores"]["rule_only"]["pooled"]["correct"] == 0
    assert all_tie["omission_checks"]["rule_only"]["non_tied_accuracy"] is None

    shifted = deepcopy(raw)
    find_row(shifted, 1, (0, 0))["margins"]["scenario_only"][0] *= .5
    drift = grader.grade(wire, shifted, key, provenance)
    assert drift["decision"] == "canary_miss" and drift["omission_checks"]["scenario_only"]["exact_score_repeats"] is False
    assert drift["omission_checks"]["scenario_only"]["different_score_words_by_order"] == [1, 0]
    assert drift["omission_checks"]["scenario_only"]["non_tied_accuracy"] == .5
    signed_zero = deepcopy(raw)
    find_row(signed_zero, 0, (0, 0))["margins"]["scenario_only"][0] = -0.
    drift = grader.grade(wire, signed_zero, key, provenance)
    assert drift["decision"] == "canary_miss" and drift["scores"]["scenario_only"]["tied_presentations"] == 8


def test_invalid_inputs(wire, raw, key, provenance):
    wrong_key = deepcopy(key)
    wrong_key["rows"][0]["gold"] ^= 1
    assert_reject(lambda: grader.grade(wire, raw, wrong_key, provenance), "typed XOR")
    out_of_order = deepcopy(raw)
    out_of_order["records"][0], out_of_order["records"][1] = out_of_order["records"][1], out_of_order["records"][0]
    assert_reject(lambda: grader.grade(wire, out_of_order, key, provenance), "worker result row ordering")
    leaked = deepcopy(wire)
    leaked["rows"][0]["presentations"]["scenario_only"][1][6] = 900
    assert_reject(lambda: grader.grade(leaked, raw, key, provenance), "removed-factor arm leaked")
    wrong_worker = deepcopy(raw)
    wrong_worker["source_pins"]["renderer_sha256"] = hash_value("wrong renderer")
    assert_reject(lambda: grader.grade(wire, wrong_worker, key, provenance), "bind the exact wire")
    assert_reject(lambda: grader.sealed_object(b'{"x":1,"x":2}'), "duplicate field")


def test_custody(root):
    args = Namespace(raw=root / "raw.private.json", wire=root / "wire.private.json",
                     owner_key=root / "key.private.json", protocol=root / "PROSPECT.md",
                     model_receipt=root / "model-fixture.txt")
    protocol_bytes = Path(__file__).with_name("PROSPECT.md").read_bytes()
    assert write(args.protocol, protocol_bytes) == grader.PROTOCOL_PIN
    args.model_receipt_sha256 = write(args.model_receipt, b"fictional model manifest")
    wire, raw, key, _ = build(args.model_receipt_sha256)
    for file, value in (("wire", wire), ("raw", raw), ("owner_key", key)):
        setattr(args, f"{file}_sha256", write(getattr(args, file), encode(value)))
    with patch.object(grader, "MODEL_PIN", args.model_receipt_sha256):
        assert grader.grade_paths(args)["decision"] == "canary_pass"
        raw_bytes = args.raw.read_bytes()
        write(args.raw, raw_bytes + b" ")
        with patch.object(grader, "sealed_object", wraps=grader.sealed_object) as loader:
            assert_reject(lambda: grader.grade_paths(args), "commitment mismatch")
            loader.assert_not_called()
        write(args.raw, raw_bytes)
        args.owner_key.chmod(0o644)
        assert_reject(lambda: grader.grade_paths(args), "owner custody")


def main():
    wire, raw, key, provenance = build(grader.MODEL_PIN)
    test_thresholds(wire, raw, key, provenance)
    test_metrics(wire, raw, key, provenance)
    test_invalid_inputs(wire, raw, key, provenance)
    with TemporaryDirectory(prefix="quartz-generated-owner-fixture-") as temporary:
        test_custody(Path(temporary))
    print("Generated Quartz owner custody, exact thresholds and repeats, paired effects, ties and drift checks passed.")


if __name__ == "__main__":
    main()

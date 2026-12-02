"""Verify E224's registered no-go and exact safe custody without model inputs."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
R = ROOT / "receipts"
EXPECTED = {
    "calibration-decision.json": "fe2580521d6aadc59eaefc10d82c5fc09e5855bf6901f42863eccfc4b3ea608c",
    "calibration-offsets.json": "dc9ce5188f49289d1d55cd2130905ade821329691581b7e02b1af0359c5b19f1",
    "calibration-terminal.json": "277f53cf841303efefe4c2fb016eedbbd98be447456623fa3ada205187f52629",
    "role-source-receipt.json": "44d4c4191c5711bce1b5ae4aaf72e766a54426a11a11d138856031afb6adb85a",
    "qualification.json": "3b200a7b37c89d5976ea7dece6e5e9245719ea059d034fcf53d470ec826321bb",
    "independent-source-verification.json": "50f40716fa81ed2ba31d8e653fa155fabf19dded0784f6fa83e90b38ca850442",
    "independent-calibration-wire-verification.json": "2eb743f6949e6e3b34718ed08c2b90aaa21145c6b23cdee8d73cfe6b05f766cc",
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load(name):
    body = (R / name).read_bytes()
    check(sha256(body).hexdigest() == EXPECTED[name], name)
    return json.loads(body)


def verify():
    c = {n: load(n) for n in EXPECTED}
    c0 = c["calibration-decision.json"]
    role = c["role-source-receipt.json"]
    term = c["calibration-terminal.json"]
    fit = c["calibration-offsets.json"]
    lock = json.loads((ROOT / "SCORE_LOCK_E224.json").read_bytes())
    own = {name: sha256((ROOT / "reader-stage" / name).read_bytes()).hexdigest() for name in c0["frozen_protocol_pins"]}
    check(c0["frozen_protocol_pins"] == role["frozen_protocol_pins"] == fit["frozen_protocol_pins"] == own,
          "scoring protocol hashes")
    check(c0["role"] == role["role"] == term["role"] == fit["role"] == "calibration"
          and c0["rows"] == role["rows"] == fit["rows"] == 192
          and c0["source_receipt_sha256"] == fit["calibration_source_receipt_sha256"] == EXPECTED["role-source-receipt.json"]
          and c0["score_seal_sha256"] == term["score_seal_sha256"] == fit["calibration_score_seal_sha256"]
          and fit["labels_opened"] is False and c0["labels_read_after_score_and_offset_seals"] is True
          and c0["publisher_sidecar_labels_equal"] is True and c0["leaderboard_opened"] is False
          and role["held_source_opened"] is False and role["scorer_role_opened"] is False
          and c0["calibration_offsets_sha256"] == EXPECTED["calibration-offsets.json"]
          and term["status"] == "sealed-complete", "stopped study exact custody")
    expected = dict(zip(
        (f"{s}-lower_lr_kl05-{a}" for s in (731201, 731211, 731221) for a in ("dot", "kam")),
        (109, 109, 108, 108, 106, 112),
    ))
    expected["0-untouched-pretrained"] = 112
    observed = {k: x["raw_pooled"]["correct"] for k, x in c0["by_checkpoint"].items()}
    check(observed == expected, "all seven raw pooled counts")
    check(all(c0["by_checkpoint"][tag]["raw_pooled"]["denominator"] == 192
              and c0["by_checkpoint"][tag]["raw_pooled"]["accuracy"] == hits / 192
              for tag, hits in observed.items()), "count-rate equality")
    gate = c0["competence"]
    x, y = 112 / 192, 99 / 192
    passed = x >= lock["min_untouched_pooled"] and x > y
    check(gate == {"untouched_pooled_correct": 112, "untouched_pooled_accuracy": x,
                   "invariant_choice_correct": 99, "invariant_choice_accuracy": y, "passed": passed}
          and not passed and x > y, "failed registered untouched competence")
    repeats = [(line.split()[0]) for line in (R / "offset-replay.sha256").read_text().splitlines()]
    check(repeats == [EXPECTED["calibration-offsets.json"]] * 2, "exact offset replay commitments")
    return {"verified_exact_aggregate_receipts": len(c), "calibration_cases": 192, "held_reader_scoring_released": False,
            "untouched_pooled_correct": 112, "lexical_invariant_correct": 99, "minimum_pooled_accuracy": .6,
            "competence_gate_passed": False, "seven_raw_pooled_counts": observed,
            "timing_job_status_only_no_latency_promotion": True}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))

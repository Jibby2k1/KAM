"""Role and immutable policy authentication for the E224 reader."""

from math import isfinite
from pathlib import Path

from common import HERE, HEX, checked, digest, key, plan, read, require

LABEL_IDS = [362, 426]
ROLES = ("calibration", "held")
BASE = "0-untouched-pretrained"
SEEDS = (731201, 731211, 731221)


def design():
    cfg = plan()
    lock = read(HERE / "SCORE_LOCK_E224.json")
    receipt = checked(HERE / "SOURCE_QUALIFICATION_E224.json", lock["source_qualification_sha256"])
    v = checked(HERE / "independent-source-verification.json", lock["source_readback_sha256"])
    hist = checked(HERE / "checkpoints.json", cfg["model"]["checkpoint_roster_sha256"])
    require(digest(HERE / "selection.json") == cfg["model"]["selection_sha256"] == hist["selection_sha256"]
            and digest(HERE / "PROSPECTIVE_E224.md") == lock["prospective_sha256"]
            and receipt["status"] == "qualified" and receipt["study"] == lock["source_study"]
            and receipt["official_archive_sha256"] == lock["archive_sha256"]
            and v["qualification_sha256"] == lock["source_qualification_sha256"]
            and v["registered_component_graph_exact"] is True and v["leaderboard_members_opened"] is False
            and all(v["native_roles_exact"][r]["rows_verified"] == lock["source_role_rows"][r] for r in ROLES)
            and lock["source_role_rows"] == {"calibration": 192, "held": 1267}
            and cfg["batch"] == 8 and set(hist["models"]) == {key(c) for c in cfg["checkpoints"]},
            "frozen source experiment or historical checkpoint roster differs")
    gap_offsets(lock, hist["models"])
    return cfg, lock, hist["models"], receipt


def pins():
    names = ("PROSPECTIVE_E224.md", "SCORE_PROTOCOL_E224.md", "SCORE_LOCK_E224.json",
             "E191_READER_INPUTS.sha256", "E209_SCORE_HELPERS.sha256")
    return {name: digest(HERE / name) for name in names}


def gap_offsets(lock, models):
    obj = checked(HERE / "GAP_TRANSFER_OFFSETS.json", lock["gap_transfer_offsets_sha256"])
    require(obj["study"] == "kam-e209-gap-fresh-order-and-calibration-v1" and obj["role"] == "calibration"
            and obj["labels_opened"] is False and obj["method"] == "mean raw two-order common center"
            and set(obj["offsets"]) == set(models) and all(isfinite(v) for v in obj["offsets"].values()),
            "prior GAP calibration transfer changes exact checkpoint offsets")
    return obj["offsets"]


def calibration_offsets(path, pin, lock, models):
    require(path is not None and pin is not None, "missing WinoGrande offset custody seal")
    fit = checked(path, pin)
    require(fit["study"] == lock["study"] and fit["role"] == "calibration" and fit["frozen_protocol_pins"] == pins()
            and fit["labels_opened"] is False and fit["rows"] == lock["source_role_rows"]["calibration"]
            and fit["method"] == "mean raw two-order common center"
            and set(fit["offsets"]) == set(models) and all(isfinite(v) for v in fit["offsets"].values())
            and all(isinstance(fit[field], str) and HEX.fullmatch(fit[field])
                    for field in ("calibration_score_seal_sha256", "calibration_source_receipt_sha256")),
            "calibration offset custody changed")
    return fit


def gate(a, lock, models):
    require(all(v is not None for v in (a.offset_file, a.offset_pin, a.dev_decision, a.dev_pin)),
            "held locked pending both label-free offsets and competence decision")
    fit = calibration_offsets(a.offset_file, a.offset_pin, lock, models)
    decision = checked(a.dev_decision, a.dev_pin)
    actual = decision["competence"]
    n = lock["source_role_rows"]["calibration"]
    for k in ("untouched_pooled_correct", "invariant_choice_correct"):
        require(type(actual[k]) is int and 0 <= actual[k] <= n, "invalid calibration count")
    pooled = actual["untouched_pooled_correct"] / n
    comparator = actual["invariant_choice_correct"] / n
    require(decision["study"] == lock["study"] and decision["role"] == "calibration" and decision["rows"] == n
            and decision["aggregate_only"] is True and decision["labels_read_after_score_and_offset_seals"] is True
            and decision["frozen_protocol_pins"] == pins()
            and decision["calibration_offsets_sha256"] == a.offset_pin
            and decision["score_seal_sha256"] == fit["calibration_score_seal_sha256"]
            and decision["source_receipt_sha256"] == fit["calibration_source_receipt_sha256"]
            and actual["untouched_pooled_accuracy"] == pooled and actual["invariant_choice_accuracy"] == comparator
            and pooled >= lock["min_untouched_pooled"] and pooled - comparator > lock["min_untouched_margin_over_invariant_choice"]
            and actual["passed"] is True, "calibration competence decision does not release held")
    return fit, decision


def release(a, lock, models, role_receipt=None):
    if a.role == "calibration":
        # Cal wire preparation and scoring have no paths to an unrelated phase.
        require(all(v is None for v in (a.offset_file, a.offset_pin, a.dev_decision, a.dev_pin)),
                "calibration cannot be conditioned on another role")
    else:
        gate(a, lock, models)
    if role_receipt is not None:
        require(role_receipt["offsets_sha256"] == a.offset_pin and role_receipt["calibration_decision_sha256"] == a.dev_pin,
                "role materialization and requested release differ")


def checked_role(a, cfg, lock, qualification):
    r = checked(a.source, a.source_pin)
    n = lock["source_role_rows"][a.role]
    rp = qualification["private_commitments"][a.role]
    bins = r["width_buckets"]
    require(r["study"] == lock["study"] and r["role"] == a.role and r["rows"] == n and r["presentations"] == 2 * n
            and r["frozen_protocol_pins"] == pins() and r["source_qualification_sha256"] == lock["source_qualification_sha256"]
            and r["source_readback_sha256"] == lock["source_readback_sha256"] and r["label_ids"] == LABEL_IDS
            and r["qualified_blind_source_sha256"] == rp["blind_source_sha256"]
            and r["qualified_scorer_join_sha256"] == rp["scorer_join_sha256"]
            and isinstance(r["reader_wire_sha256"], str) and HEX.fullmatch(r["reader_wire_sha256"])
            and sum(bins.values()) == 2 * n and set(bins) <= set(map(str, cfg["bucket_ceilings"]))
            and all(type(x) is int and x > 0 for x in bins.values())
            and r["scorer_role_opened"] is False and r["held_source_opened"] == (a.role == "held")
            and r["native_sentence_candidate_and_blank_offsets_exact"] == 2 * n,
            "unqualified role input or violated reading boundary")
    return r


def release_cli(parser):
    for name in ("offset-file", "dev-decision"):
        parser.add_argument("--" + name, type=Path)
    for name in ("offset-pin", "dev-pin"):
        parser.add_argument("--" + name)

"""Public source, checkpoint and continuation-calibration release locks."""

from pathlib import Path

from common import HERE, HEX, checked, digest, key, plan, read, require

BASE = "0-untouched-pretrained"
ROLES = ("calibration", "held")
SEEDS = (731201, 731211, 731221)


def design():
    cfg = plan()
    lock = read(HERE / "SCORE_LOCK_E233.json")
    qual = checked(HERE / "SOURCE_QUALIFICATION_E224.json", lock["source_qualification_sha256"])
    source_audit = checked(HERE / "independent-source-verification.json", lock["source_readback_sha256"])
    models = checked(HERE / "checkpoints.json", cfg["model"]["checkpoint_roster_sha256"])
    require(__debug__ and cfg["batch"] == 8 and lock["role_counts"] == {"calibration": 192, "held": 1267}
            and qual["status"] == "qualified" and qual["study"] == lock["source_study"]
            and qual["official_archive_sha256"] == lock["archive_sha256"]
            and source_audit["qualification_sha256"] == lock["source_qualification_sha256"]
            and source_audit["registered_component_graph_exact"] and not source_audit["leaderboard_members_opened"]
            and all(source_audit["native_roles_exact"][r]["rows_verified"] == lock["role_counts"][r] for r in ROLES)
            and digest(HERE / "selection.json") == cfg["model"]["selection_sha256"] == models["selection_sha256"]
            and set(models["models"]) == {key(t) for t in cfg["checkpoints"]} and key(cfg["checkpoints"][0]) == BASE,
            "historical checkpoints or independently qualified WinoGrande roster differs")
    return cfg, lock, models["models"], qual


def pins():
    names = ("E233_PROTOCOL_PRECAL.sha256", "PROSPECTIVE_E233.md", "SCORE_LOCK_E233.json", "E191_READER_INPUTS.sha256")
    return {name: digest(HERE / name) for name in names}


def role_assignments(cfg, role):
    return cfg["checkpoints"][:1] if role == "calibration" else cfg["checkpoints"]


def competence(a, lock):
    require(a.calibration_file is not None and isinstance(a.calibration_pin, str)
            and HEX.fullmatch(a.calibration_pin), "missing continuation calibration commitment")
    r = checked(a.calibration_file, a.calibration_pin)
    n = lock["role_counts"]["calibration"]
    c = r["competence"]
    strict = c["untouched_strict_correct"]
    lexical = c["invariant_choice_correct"]
    require(r["study"] == lock["study"] and r["role"] == "calibration" and r["rows"] == n
            and r["frozen_protocol_pins"] == pins() and r["aggregate_only"] is True
            and r["publisher_inline_and_sidecar_labels_equal"] is True
            and r["labels_read_after_all_score_seals"] is True
            and r["held_token_or_source_rows_read"] is False
            and r["scored_checkpoint_tags"] == [BASE]
            and isinstance(r["source_role_receipt_sha256"], str) and HEX.fullmatch(r["source_role_receipt_sha256"])
            and isinstance(r["checkpoint_terminal_index_sha256"], str) and HEX.fullmatch(r["checkpoint_terminal_index_sha256"])
            and type(strict) is int and type(lexical) is int and 0 <= strict <= n and 0 <= lexical <= n
            and c["untouched_strict_accuracy"] == strict / n and c["invariant_choice_accuracy"] == lexical / n
            and strict / n >= lock["calibration_threshold_strict"] and strict > lexical and c["passed"] is True,
            "continuation calibration does not release held")
    return r


def release(a, lock, receipt=None):
    if a.role == "calibration":
        require(a.calibration_file is None and a.calibration_pin is None, "calibration must run independently")
    else:
        competence(a, lock)
    if receipt is not None:
        require(receipt["calibration_decision_sha256"] == a.calibration_pin, "input uses a different continuation release")


def checked_role(a, cfg, lock, qualification):
    r = checked(a.source, a.source_pin)
    n = lock["role_counts"][a.role]
    qual = qualification["private_commitments"][a.role]
    require(r["status"] == "qualified" and r["study"] == lock["study"] and r["role"] == a.role
            and r["frozen_protocol_pins"] == pins() and r["rows"] == n and r["requests"] == 2 * n
            and r["source_qualification_sha256"] == lock["source_qualification_sha256"]
            and r["qualified_blind_source_sha256"] == qual["blind_source_sha256"]
            and r["qualified_scorer_join_sha256"] == qual["scorer_join_sha256"]
            and isinstance(r["reader_wire_sha256"], str) and HEX.fullmatch(r["reader_wire_sha256"])
            and r["incompatible_source_rows"] == 0 and r["gold_role_opened"] is False
            and r["held_blind_source_opened"] == (a.role == "held")
            and r["official_preprocessor_git_blob_sha1"] == lock["preprocessor_git_blob_sha1"]
            and r["exact_prefix_splits"] == 2 * n and r["no_truncation_or_special_tokens"] is True,
            "inference source role was incomplete or violated chronology")
    shapes = r["shapes"]
    require(shapes and all(set(s) == {"ceil", "rows", "max_target_tokens"} and s["ceil"] in cfg["bucket_ceilings"]
                           and type(s["rows"]) is int and s["rows"] > 0 and type(s["max_target_tokens"]) is int
                           and 0 < s["max_target_tokens"] <= s["ceil"] for s in shapes)
            and [s["ceil"] for s in shapes] == sorted({s["ceil"] for s in shapes})
            and sum(x["rows"] for x in shapes) == 2 * n, "candidate shape budget differs")
    release(a, lock, r)
    return r


def gate_cli(parser):
    parser.add_argument("--calibration-file", type=Path)
    parser.add_argument("--calibration-pin")

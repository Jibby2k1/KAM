"""Generated-only E663 blind/owner ingest and gate fixture using one off-roster family."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os

import source_e663 as stage

TOKENIZER_DIR = Path("/private/tmp/kam-day-nov30/llama-tokenizer/model")


def declines(call, reason):
    try:
        call()
    except stage.Stop as error:
        assert str(error) == "e663-source-" + reason
    else:
        raise AssertionError("control must fail closed")


def positive_grade(stage_pin, source_pin):
    timing = dict.fromkeys(stage.TIMING_FIELDS, 0.1)
    return {
        "study": stage.STUDY, "status": "commissioning-graded", "role": "commissioning",
        "stage_sha256": stage_pin, "source_sha256": source_pin, "protocol_sha256": stage.PROTOCOL,
        "registration_sha256": stage.REGISTRATION, "e644_grade_sha256": stage.E644_GRADE,
        "families": 64, "views": 1024, "technical_pass": True, "raw_engagement_passed": True, "weighted_engagement_passed": True, "joint_engagement_passed": True, "match_engagement_passed": True, "weighted_projection_calls": 5472, "stock_floor": 48, "stock_pass": True,
        "complete": True, "stock_strict_both_layout_all_sixteen": 48,
        "assessment_engineering_fit": True, "assessment_projected_seconds": stage.check_projection(timing),
        "engineering_timing": timing, "keys_stayed_local": True,
        "matching_timing": {"measured_total_s": .03, "max_family_s": .001, "projected_assessment_matching_s": .128},
        "complete_compact_inputs_authenticated_before_key": True, "row_scores_or_targets_emitted": False,
        "roster_sha256": stage.roster_sha(stage.family_ids("commissioning")),
        "worker_receipt_sha256": "a" * 64, "owner_receipt_sha256": "b" * 64,
        "compact_sha256": "c" * 64, "prompt_sha256": "d" * 64,
        "technical_sha256": "e" * 64, "score_sha256": "f" * 64, "source_stratum_order_sha256": "1" * 64,
    }


def fixture():
    config, original_atoms = stage.static()
    tok = stage.codec.tokenizer(config, TOKENIZER_DIR)
    family = stage.digest(b"E663-out-of-roster-family")
    aliases = tuple(map(int, config["fixture"]["aliases"]))
    codes = tuple(config["fixture"]["codes"])
    rows, keys = stage.compile_family(tok, config, family, aliases, codes, (1, 0, 1))
    atoms = {"alias_prefix_ids": {str(alias): tok.encode(str(alias)[:3], add_special_tokens=False).ids[0]
                                  for alias in aliases},
             "code_token_ids": {code: tok.encode(" " + code, add_special_tokens=False).ids[0]
                                for code in codes}}
    skeletons = original_atoms["skeleton_by_layout"]
    stage.check_worker_rows(rows, (family,), skeletons, atoms)
    stage_id, source_id, authed = "2" * 64, "3" * 64, "4" * 64
    assert len(stage.b8_groups(rows)) == 2 and all(len(group) == 8 for group in stage.b8_groups(rows))
    assert all(set(row) == stage.WORKER_FIELDS for row in rows)
    assert all(set(key) == stage.OWNER_FIELDS and key["target_token_id"] != key["other_token_id"] for key in keys)

    mutated = deepcopy(rows)
    mutated[2]["target_token_id"] = keys[2]["target_token_id"]
    declines(lambda: stage.check_worker_rows(mutated, (family,), skeletons, atoms), "worker-exact-row-no-owner-keys")
    mutated = deepcopy(rows)
    mutated[0], mutated[1] = mutated[1], mutated[0]
    declines(lambda: stage.check_worker_rows(mutated, (family,), skeletons, atoms), "exact-blind-physical-order")
    mutated = deepcopy(rows)
    mutated[0]["tokens"][67] += 1
    declines(lambda: stage.check_worker_rows(mutated, (family,), skeletons, atoms), "exact-layout-token-skeleton")
    mutated = deepcopy(rows)
    swapped = tuple(atoms["code_token_ids"].values())
    mutated[0]["tokens"][13], mutated[0]["tokens"][24] = swapped
    if mutated[0]["tokens"] == rows[0]["tokens"]:
        mutated[0]["tokens"][13], mutated[0]["tokens"][24] = swapped[::-1]
    declines(lambda: stage.check_worker_rows(mutated, (family,), skeletons, atoms), "unique-finite-token-only-row")

    with TemporaryDirectory(prefix="e663-source-fixture-") as temp:
        base = Path(temp).resolve()
        auth_doc = {
            "study": stage.STUDY, "status": "owner-authorized-e663-source-role", "role": "commissioning",
            "stage_sha256": stage_id, "source_sha256": source_id,
            "protocol_sha256": stage.PROTOCOL, "registration_sha256": stage.REGISTRATION,
            "e644_grade_sha256": stage.E644_GRADE, "commissioning_grade_sha256": None,
            "allow_role_materialization": True,
        }
        auth = base / "fixture-auth.json"
        auth_raw = stage.wire(auth_doc)
        stage.write(auth, auth_raw)
        auth_sha = stage.digest(auth_raw)
        assert stage.authorization(auth, auth_sha, "commissioning", stage_id, source_id, None) == auth_sha
        declines(lambda: stage.authorization(auth, auth_sha, "assessment", stage_id, source_id, "1" * 64),
                 "exact-separate-owner-role-authorization")

        with patch.object(stage, "family_ids", lambda _: tuple(stage.digest(f"off-roster-{i}".encode())
                                                                   for i in range(64))):
            grant = positive_grade(stage_id, source_id)
            commission = base / "fixture-commission.json"
            grant_raw = stage.wire(grant)
            stage.write(commission, grant_raw)
            grade_sha = stage.digest(grant_raw)
            assert stage.scope_gate("assessment", stage_sha256=stage_id, source_sha256=source_id,
                                    commissioning_grade=commission, commissioning_grade_sha256=grade_sha) == grade_sha
            declines(lambda: stage.scope_gate("commissioning", stage_sha256=stage_id, source_sha256=source_id,
                                               commissioning_grade=commission, commissioning_grade_sha256=grade_sha),
                     "commissioning-cannot-read-assessment-input")
            low = grant | {"stock_strict_both_layout_all_sixteen": 47}
            declines(lambda: stage.positive_commission(low, stage_id, source_id),
                     "complete-commissioning-competence-and-custody")
            weak = grant | {"joint_engagement_passed": False}
            declines(lambda: stage.positive_commission(weak, stage_id, source_id),
                     "exact-positive-commissioning-scope")
            bad_match = grant | {"engineering_timing": grant["engineering_timing"] |
                                 {"max_complete_family_capture_and_plan_s": 0.2}}
            declines(lambda: stage.positive_commission(bad_match, stage_id, source_id),
                     "consistent-complete-commission-on-host-capture")
            mismatch = grant | {"assessment_projected_seconds": 0.1}
            declines(lambda: stage.positive_commission(mismatch, stage_id, source_id),
                     "positive-finite-assessment-engineering")

        with patch.multiple(stage, ROLES={"commissioning": 1}, family_ids=lambda _: (family,),
                            stage=lambda source_pin: source_pin,
                            static=lambda: (config, original_atoms | {"role_atoms": {"commissioning": atoms}}),
                            compile_role=lambda *_: (rows, keys)):
            root = base / "generated-scope"
            worker_receipt = stage.worker_receipt("commissioning", stage_id, source_id, None, authed,
                                                  b"".join(map(stage.wire, rows)))
            worker_pin, owner_pin = stage.write_role(root, worker_receipt, rows, keys)
            assert set(os.listdir(root / "worker")) == stage.WORKER_FILES
            checked_worker, checked = stage.load_worker(root / "worker", worker_pin,
                                                       stage_sha256=stage_id, role="commissioning")
            assert checked_worker == worker_receipt and checked == rows
            _, checked_owner = stage.load_owner(root / "owner", owner_pin, checked_worker, worker_pin, checked,
                                               tokenizer_dir=TOKENIZER_DIR)
            assert checked_owner == keys
            declines(lambda: stage.load_owner(root / "owner", owner_pin, checked_worker, worker_pin, rows[:-1],
                                              tokenizer_dir=TOKENIZER_DIR), "owner-authenticates-pinned-worker-first")
            nested = root / "worker" / "keys.private.jsonl"
            stage.write(nested, b"fake fixture file\n")
            declines(lambda: stage.load_worker(root / "worker", worker_pin, stage_sha256=stage_id,
                                              role="commissioning"), "exact-closed-owner-directory-entries")
            nested.unlink()
            declines(lambda: stage.write_role(root, worker_receipt, rows, keys), "fresh-local-role-directory")

    return {
        "study": stage.STUDY, "generated_off_roster_only": True,
        "views": len(rows), "physical_b8_groups": 2,
        "exact_token_only_shape_and_order": True, "owner_and_worker_locks_verified": True,
        "failed_shadow_owner_scope_geometry_tradeoffs": True, "actual_roles_or_existing_keys_opened": False,
    }


if __name__ == "__main__":
    print(json.dumps(fixture(), sort_keys=True, separators=(",", ":")))

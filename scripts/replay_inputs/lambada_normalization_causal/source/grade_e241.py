"""Authenticate all blinded E241/E225/E200 scores before the separate role read."""
from argparse import ArgumentParser
from math import fsum, isfinite, isclose
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np

from common import checked, digest, read, require, write
from grade import sort_roles
from causal_e225 import mode_name
from grade_e225 import read_seal as historical_e225
from grade_layerwise import parent_records, parity, scores as check_records
from late_e241 import ACTIVE, ARMS, HERE, MODES, WIDTH_STEPS, pool, setup
from score_e232 import historical_rows_exact, score_numpy


def admission_checked(admit, lock, source):
    a = admit["future"]
    expect_count = len(MODES)+(len(ARMS)-1)*len(ACTIVE)
    require(admit["go"] is True and admit["wire_opened"] is False and admit["roles_available"] is False and
            admit["e232_admission_sha256"] == lock["e232_admission_sha256"] and
            admit["e232_summary_sha256"] == lock["e232_summary_sha256"] and
            a["earlier_exact_comparisons"] == expect_count == 58 and
            a["changed_future_ids_only"] == lock["batch"] and
            a["width"] == lock["generated_future_token_mutation"]["width"] and a["positions_per_word"] == 2 and
            set(a["later_changed_modes_by_arm"]) == set(ARMS) and
            all(0 < n <= len(MODES if k=="no_op" else ACTIVE) for k,n in a["later_changed_modes_by_arm"].items()) and
            admit["rms_source"]["forward_explicit_fields_sha256"] ==
                "fe729a0df4d13b179266dd7976f56770513c5431c134f2d20c7fc30f1851201b" and
            0 < max(admit["peak_device"].values()) <= lock["limits"]["allocator_cap_bytes"],
            "Missing pre-wire exact source, future causal proof or scope")
    shapes = admit["by_width"]
    require(set(shapes) == {str(x) for x in WIDTH_STEPS} and
            all(x["raw_and_original_e225_parity"] is True and x["pre_post_numerical_pass"] is True and
                0 < min(x["warm_s"],x["recorded_s"]) and isfinite(max(x["warm_s"],x["recorded_s"]))
                for x in shapes.values()), "Missing width-specific raw or numeric admission")
    projected = fsum(((w["rows"]+7)//8)*max(shapes[str(w["ceiling"])]["warm_s"],
                      shapes[str(w["ceiling"])]["recorded_s"]) for w in source["width_buckets"])
    caps = lock["limits"]
    require(projected == admit["projected_main_s"] and
            0 < admit["projected_all_in_s"] <= caps["max_projected_s"] and
            isclose(admit["spent_pre_wire_s"] + caps["headroom"]*projected + caps["closeout_s"],
                    admit["projected_all_in_s"], rel_tol=1e-14), "Generated timing projection mismatch")
    return True


def current(a, cfg, source, lock, e222):
    t = read(a.run/"terminal.json")
    seal = checked(a.run/"score-seal.json", a.seal)
    require(t["status"] == "blinded-sealed-awaiting-historical-parity" and t["grade_ready"] is True and
            t["wire_opened"] is True and t["seal_sha256"] == a.seal and
            0 < t["elapsed_seconds"] < lock["limits"]["application_s"] and seal["study"] == lock["study"] and
            seal["checkpoint"] == lock["checkpoint"] and seal["wire_sha256"] == lock["source_wire_sha256"] and
            seal["roles_available"] is False and seal["tensors_persisted"] is False and
            seal["wire_opened_after_all_generated_checks"] is True and seal["native_pooled_gate"] is True and
            seal["prior_e232_admission_sha256"] == lock["e232_admission_sha256"] and seal["runtime"] == cfg["runtime"] and
            seal["manifest_sha256"] == a.manifest and
            digest(HERE/"E241_STAGE.sha256") == a.manifest and
            seal["protocol_sha256"] == digest(HERE/"PROTOCOL_E241.md") and
            seal["lock_sha256"] == digest(HERE/"LOCK_E241.json"), "Current E241 blinded seal is incomplete")
    admit = checked(a.run/"admission.json", seal["admission_sha256"])
    admission_checked(admit, lock, source)
    item = checked(a.run/"private-blinded-scores.json", seal["private_sha256"])
    require(set(item) == {"arms","numeric_batches","pooled","peak"} and
            0 < max(item["peak"].values()) <= lock["limits"]["allocator_cap_bytes"] and
            set(item["arms"]) == set(ARMS), "Wrong private scalar or score arm schema")
    arms = item["arms"]
    baseline = arms["no_op"]
    expected_shape = check_records(baseline, source)
    for name in ARMS[1:]:
        x = arms[name]
        require(set(x) == set(ACTIVE) and
                check_records({**x,"full":baseline["full"],"local":baseline["local"]},source) == expected_shape,
                "Wrong scalar layout or immutable word/step denominator")
    pooled = pool(item["numeric_batches"], lock, e222["limits"], source)
    require(pooled == item["pooled"] and pooled["all_passed"], "Independent guarded BF16 movement did not replay")
    return arms, pooled


def historical_checks(a, cfg, parent, e214, source, models, e222, e225, lock, arms):
    require(digest(a.e225_run/"terminal.json") == lock["e225_terminal_sha256"] and
            digest(a.e222_receipt) == lock["e222_generated_sha256"],
            "Historical untouched receipt or generated dependency changed")
    old_args = SimpleNamespace(run=a.e225_run, seal=lock["historical_e225_score_seal_sha256"], e222_receipt=a.e222_receipt)
    tag, old, _, _ = historical_e225(old_args, cfg, e214, source, models, e222, e225)
    pre = historical_rows_exact(old["original"], old["patched"]["final_norm_input"], arms, lock["words"])
    require([pre["no_op_rows"],pre["e225_late_projected_rows"],pre["e225_late_rotated_rows"]] == [2560,2048,2048],
            "E225 historical scalar denominator changed")
    e200 = parent_records(a.e200_run, cfg, parent, {**e214,"checkpoints":[lock["checkpoint"]]}, source, models)
    audit = parity({tag:{"by_mode":arms["no_op"]}}, e200)
    require(audit["rows"] == 2560, "E200 original scalar denominator changed")
    return {"original_versus_e225_and_late_arm_parity": pre,
            "original_versus_e200": {"rows": audit["rows"], "passed": audit["passed"]},
            "passed": pre["passed"] and audit["passed"]}


def orient(arms, roles, words):
    inverse = {"a":"b","b":"a"}
    result = {}
    for scope in ("true_center","sham_center"):
        result[scope] = {}
        rows = []
        for i in range(words):
            role = roles[str(i)]
            true, normal = role["target_center"],role["target_neighbors"]
            c = true if scope=="true_center" else inverse[true]
            other = inverse[normal]
            rows.append([mode_name(c, s+d) for s,d in
                         ((other,other),(normal,other),(other,normal),(normal,normal))])
        for arm, modes in arms.items():
            result[scope][arm] = np.asarray([[(modes[m][i]["word_nll"],modes[m][i]["greedy_word"])
                                              for m in order] for i,order in enumerate(rows)])
    return result


def grade(a):
    lock, _, (cfg,parent,e214,source,_,models,e222,e225) = setup()
    arms, pooled = current(a, cfg, source, lock, e222)
    audit = historical_checks(a, cfg, parent, e214, source, models, e222, e225, lock, arms)
    record = {"study":lock["study"], "fixed_exposed_cohort":True, "native_words":lock["words"],
              "native_teacher_forced_steps":lock["target_steps"], "aggregate_only":True,
              "historical_parity":audit, "pooled_blind_numerics":pooled, "score_seal_sha256":a.seal,
              "e200_seal_sha256":lock["historical_e200_score_seal_sha256"],
              "e225_seal_sha256":lock["historical_e225_score_seal_sha256"],
              "e232_admission_sha256":lock["e232_admission_sha256"],
              "conditional_bootstrap":lock["paired_draws"]}
    if not audit["passed"]:
        print(write(a.output,{**record,"status":"historical-exact-parity-stop","roles_opened":False},sync=True))
        raise SystemExit(2)
    roles = checked(a.roles, source["group_map_sha256"])
    sort_roles(roles,source)
    observed = score_numpy(orient(arms, roles, lock["words"]), lock, word_count=lock["words"])
    print(write(a.output,{**record,"status":"fixed-cohort-exploratory-complete","roles_opened":True,
                          "roles_opened_after_historical_and_numerical_exact_gates":True,**observed},sync=True))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("run","e225-run","e200-run","e222-receipt","roles","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("seal","manifest"):
        parser.add_argument("--"+name,required=True)
    os.umask(0o077)
    grade(parser.parse_args())

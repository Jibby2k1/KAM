"""Owner-only retrospective dose ceiling on the exact completed E581 held role."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import re
import sys
from time import perf_counter
from zipfile import BadZipFile

from dose import (METRICS, contains, exact_mixed_predicates, family_intervals, need, sweep)


STUDY = "kam-conditionalqa-e588-exact-held-dose-ceiling-v1"
E581_STAGE = "e9705d9ff444a83ec85cad1c187d897993b8a12ca719d07920d46764da770be9"
E581_GRADE = "7dfdbd16f8ca4f8eecbb862a6117ffc150380022715f047821b52a466724f740"
E581_RANK = "39e92c77bb12bf59cb176fc31b6d24dcc3973b54d5c3066db1474984b4081e53"
PROTOCOL = "17e81c105fa4a7aec228696e9034793d7bf2b2f01501fa622394a16ad875b915"
HERE = Path(__file__).resolve().parent
OWN = {"PROSPECTIVE_E588.md", "README.md", "dose.py", "owner_e588.py", "fixture_e588.py",
       "generated.safe.json", "check.sh"}
PARENT = {"PROSPECTIVE_E580_E581.md", "common_e580.py", "score_e580.py", "grade_e581.py",
          "fixture_e580_e581.py", "GENERATED.safe.json", "README.md"}
FROZEN = ("directional", "ordinary", "swapped", "directional_svd16")
FIELDS = (*METRICS, "direction_bottleneck_tie", "raw_bottleneck_tie")
N = 401


def stage(path, manifest, pin, expected):
    need(path.is_absolute() and path.resolve(strict=True) == path, "canonical-stage-root")
    loc = path / manifest
    need(loc.is_file() and loc.resolve(strict=True) == loc and 0 < loc.stat().st_size <= 16384,
         "bounded-stage-manifest")
    raw = loc.read_bytes()
    need(sha256(raw).hexdigest() == pin, "stage-manifest-hash")
    seen = {}
    for line in raw.decode("ascii").splitlines():
        digest, name = line.split("  ", 1)
        member = path / name
        need(name in expected and name not in seen and member.is_file() and member.resolve(strict=True) == member
             and member.stat().st_size <= 2 * 1024 * 1024 and sha256(member.read_bytes()).hexdigest() == digest,
             "exact-stage-member")
        seen[name] = digest
    need(seen.keys() == expected, "complete-stage-roster")
    return seen


def bind_parent(path):
    stage(path, "E580_E581_STAGE.sha256", E581_STAGE, PARENT)
    sys.path.insert(0, str(path))
    common, grader = map(import_module, ("common_e580", "grade_e581"))
    need(all(Path(x.__file__).resolve() == path / (x.__name__ + ".py") for x in
             (common, grader, grader.score)), "inherited-exact-module-origin")
    need(common.SCOPES[common.HELD][:2] == (N, 374) and set(FROZEN) | {"zero"} <= set(common.ARMS[common.HELD]),
         "original-e581-frozen-arm-scope")
    return common, grader, common.stage(E581_STAGE)


def admit_completed(c, grader, cscope, config, completed):
    need(set(config) == grader.COMMON | grader.HELD_EXTRAS and config["rank_sha256"] == E581_RANK,
         "original-held-config-only")
    c.check(completed, {**cscope, "study": c.GRADE, "role": c.HELD, "phase": "held", "status": "complete",
                        "source_safe_sha256": c.E570, "handoff_sha256": config["handoff_sha256"],
                        "rank_sha256": E581_RANK, "calibration_sha256": config["calibration_sha256"],
                        "fit_sha256": c.FIT, "matrix_sha256": c.MATRICES,
                        "rank_native_exact_dyadic_stored_score_direction": True,
                        "gold_opened_only_after_complete_rank_authentication": True,
                        "pairs": N, "endpoints": 2 * N, "strong_pairs": 374,
                        "original_publisher_test_opened": False, "owner_rows_emitted": False,
                        "no_label_conditioned_capacity_oracles": True}, "e588-completed-original-held-grade")
    report = completed["aggregate"]
    need(report["pairs"] == N and report["endpoints"] == 2 * N and
         report["primary_direction_passed"] is False and report["overall_practical_transfer_gate_passed"] is False,
         "unchanged-original-transfer-stop")
    comparisons = report["paired_comparisons"][:2]
    need(len(comparisons) == 2 and
         all(row["arm"] == "directional" and row["comparator"] == comparator and row["metric"] == "direction"
             and row["practical_5pp_ruled_out"] is True and row["gate_passed"] is False
             for row, comparator in zip(comparisons, ("ordinary", "swapped"), strict=True)),
         "exact-original-practical-null")
    need(all(report["arms"][arm]["direction"] == n / N
             for arm, n in (("directional", 214), ("ordinary", 215), ("swapped", 214))),
         "exact-original-direction-counts")
    return report


def score_view(vals, ptr, ordinal):
    return vals[int(ptr[ordinal]):int(ptr[ordinal+1])]


def arm_counts(grader, zero, deployed, ptr, joined, archived_base, archived_arm):
    intervals = {k: [] for k in METRICS}
    rows = []
    at0, at1 = Counter(), Counter()
    for (i, j), _, ex, _ in joined:
        a, b = score_view(zero, ptr, i), score_view(zero, ptr, j)
        r, s = score_view(deployed, ptr, i), score_view(deployed, ptr, j)
        point = (a, b, r, s, ex)
        one = family_intervals(*point)
        for k in METRICS:
            intervals[k].append(one[k])
        for dose, previous, totals in ((Q(0), grader.row_exact(a, b, ex), at0),
                                       (Q(1), grader.row_exact(r, s, ex), at1)):
            direct = exact_mixed_predicates(*point, dose)
            need(all(direct[k] == previous[k] for k in FIELDS) and
                 all(contains(one[k], dose) == previous[k] for k in METRICS),
                 "per-component-dyadic-registration-replay")
            totals.update({k: int(direct[k]) for k in FIELDS})
        rows.append(point)
    n = len(joined)
    need(n > 0 and all(archived_base[k] == at0[k] / n and archived_arm[k] == at1[k] / n
                        for k in FIELDS), "absolute-e581-endpoint-registered-replay")
    report = {}
    for k in METRICS:
        witness, summary = sweep(intervals[k])
        maximum = summary["maximum_over_nonnegative_doses"]
        independent = sum(int(exact_mixed_predicates(*row, witness)[k]) for row in rows)
        need(independent == maximum and summary["exact_fixed_dose_counts"]["0"] == at0[k] and
             summary["exact_fixed_dose_counts"]["1"] == at1[k], "exact-mixed-score-optimal-witness")
        report[k] = {**summary, "max_extra_pairs_over_registered_dose": maximum - at1[k],
                     "max_extra_pairs_over_zero": maximum - at0[k]}
    raw_grid, direction_grid = (report[k]["exact_fixed_dose_counts"] for k in ("raw_strict", "direction"))
    need(all(raw_grid[k] <= direction_grid[k] for k in raw_grid)
         and report["raw_strict"]["maximum_over_nonnegative_doses"] <=
             report["direction"]["maximum_over_nonnegative_doses"], "raw_strict_implies_direction")
    return {"metrics": report,
            "archived_score_words_replay": {"zero_dose": dict(at0), "one_dose": dict(at1)}}


def execute(a):
    start = perf_counter()
    own = stage(HERE, "E588_STAGE.sha256", a.stage_sha256, OWN)
    need(own["PROSPECTIVE_E588.md"] == PROTOCOL, "exact-dose-prospective")
    c, grader, original_stage = bind_parent(a.e581_stage)
    config = c.record(a.existing_held_grade_config, None, private=True)
    e581 = c.record(a.completed_e581_aggregate, E581_GRADE, private=True)
    official = admit_completed(c, grader, original_stage, config, e581)
    src, rank, arr = grader.rank_auth(config, original_stage, c.HELD)
    need(rank["ranking_sha256"] == e581["ranking_sha256"] and
         src["source_safe_sha256"] == e581["source_safe_sha256"], "same-completed-archive-score-commitment")
    # The completed grade and blinded scores have both been authenticated.
    keys = c.record(config["gold"], src["owner_gold_key_sha256"], private=True, cap=3*c.MIB)
    joined = grader.owner_pairs(keys, src, arr)
    vals, ptr = arr["scores"], arr["candidate_indptr"]
    positions = {arm: i for i, arm in enumerate(c.ARMS[c.HELD])}
    original = official["arms"]
    result = {arm: arm_counts(grader, vals[positions["zero"]], vals[positions[arm]], ptr, joined,
                              original["zero"], original[arm]) for arm in FROZEN}
    direction = result["directional"]["metrics"]["direction"]
    registered_comparators = {name: result[name]["metrics"]["direction"]["exact_fixed_dose_counts"]["1"]
                              for name in ("ordinary", "swapped")}
    gap = direction["maximum_over_nonnegative_doses"] - max(registered_comparators.values())
    payload = {
        "study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": a.stage_sha256,
        "original_e581_grade_sha256": E581_GRADE, "original_blind_rank_sha256": E581_RANK,
        "original_e581_stage_sha256": E581_STAGE, "original_held_source_sha256": src["source_safe_sha256"],
        "source_role": c.HELD, "frozen_pairs": len(joined), "strong_pairs": 374,
        "exact_nonnegative_dose_ceiling": result,
        "directional_max_minus_best_fixed_comparator_pairs": gap,
        "directional_oracle_can_clear_five_pp_point_margin_vs_both_fixed_comparators":
            bool(20 * gap >= len(joined)),
        "original_e581_practical_transfer_gate_passed": False,
        "full_score_words_and_completed_grade_authenticated_before_reopening_owner_key": True,
        "label_conditioned_offline_capacity_only": True,
        "training_new_inference_or_new_held_prediction_ran": False,
        "score_rows_rational_dose_thresholds_and_owner_pairs_emitted": False,
    }
    need(perf_counter() - start < 900.0, "bounded-owner-exact-replay")
    print(c.release(a.output, "aggregate.safe.json", payload))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage-sha256", required=True)
    for name in ("e581-stage", "completed-e581-aggregate", "existing-held-grade-config", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    try:
        execute(p.parse_args())
    except (TypeError, ValueError, KeyError, OSError, RuntimeError, IndexError, OverflowError, BadZipFile) as error:
        msg = str(error)
        raise SystemExit(msg if re.fullmatch(r"e588-[A-Za-z0-9_-]+", msg)
                         else "e588-exact-owner-dose-admission-stop") from None


if __name__ == "__main__":
    main()

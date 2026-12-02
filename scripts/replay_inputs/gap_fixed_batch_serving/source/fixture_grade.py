"""Independent generated exact decision replay and matched timing checks."""
import json
from numpy import arange, array, float64, tile
from grade_e226 import agreement, call_rows, timing_summary

unit = {"timing": [{"host_s": .25, "prefill_s": .125}] * 3,
        "predictions": [[0, -.75, [[4.0, 3.0]]], [1, 4.75, [[5.0, 0.0]]]]}
ids, score, raw, time = call_rows(unit, 500, [1, 0], "single", 2, .25)
assert ids == [0, 1] and score.tolist() == [-.75, 4.75]
assert agreement(score, score, raw, raw) == {
    "cases": 2, "prediction_mismatches": 0, "exact_raw": 2,
    "max_classwise_nll_shift": 0.0, "ties": 0,
}
wrong = agreement(score, -score, raw, raw)
assert wrong["prediction_mismatches"] == 2 and wrong["max_classwise_nll_shift"] == 4.75
try:
    call_rows({**unit, "predictions": [[0, -.76, [[4.0, 3.0]]], unit["predictions"][1]]},
              500, [1, 0], "single", 2, .25)
except ValueError:
    pass
else:
    raise AssertionError("inconsistent observed logits were accepted")

# Two batches with exactly two logical requests each, three paired repeats.
mirror = array([[[.5, .3]] * 3, [[1.0, .5]] * 3], dtype=float64)
route = [{"single": {"times": mirror / 2}, "mirrored": {"times": mirror}}] * 7
report = timing_summary(route, 4, tile(arange(2), (32, 1)))
assert report["host"]["paired_saving_conditional_95"] == [.5, .5]
assert report["host"]["paired_median_saving"] == .5
assert report["host"]["single_pooled_examples_per_second"] == 2 * report["host"]["mirrored_pooled_examples_per_second"]
print(json.dumps({"generated_score_replay_passed": True, "shape_pairing_passed": True,
                  "bad_score_rejected": True, "classwise_bound_passed": True}, sort_keys=True))

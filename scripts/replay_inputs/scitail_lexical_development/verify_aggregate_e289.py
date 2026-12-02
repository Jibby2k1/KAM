"""Independent scalar consistency checks on the safe development receipt."""

import json
import math
from pathlib import Path
import sys


def near(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)


def verify(data):
    assert data["coverage"]["dev"]["source_exclusive_rows"] == 760
    assert data["coverage"]["dev"]["source_exclusive_components"] == 84
    assert data["coverage"]["train"]["source_exclusive_rows"] == 21166
    assert data["validity"]["native_test_feature_rows"] == data["validity"]["native_test_probability_rows"] == 0
    ordinary = data["ordinary_development"]["strata"]["all"]
    train = data["coverage"]["train"]
    p = (train["source_exclusive_entailment_rows"] + .5) / (train["source_exclusive_rows"] + 1)
    dev = data["coverage"]["dev"]
    positive = dev["source_exclusive_entailment_rows"]
    negative = dev["source_exclusive_neutral_rows"]
    analytic_nll = -(positive * math.log(p) + negative * math.log1p(-p)) / (positive + negative)
    intercept = ordinary["arms"]["intercept_class_majority"]
    assert near(analytic_nll, intercept["nll"]) and intercept["balanced_accuracy"] == .5
    assert near(intercept["accuracy"], negative / (positive + negative))
    for report in ordinary["arms"].values():
        assert near(report["balanced_accuracy"], (report["entailment_recall"] + report["neutral_recall"]) / 2)
        assert near(report["accuracy"], (positive * report["entailment_recall"] +
                                         negative * report["neutral_recall"]) / (positive + negative))
        assert report["entailment_rows"] + report["neutral_rows"] == 760
    paired = data["paired_development"]["strata"]
    assert (paired["all"]["pairs"], paired["all"]["groups"]) == (13, 10)
    assert (paired["non_sciq_whole_component_clean"]["pairs"],
            paired["non_sciq_whole_component_clean"]["groups"]) == (8, 6)
    for stratum in paired.values():
        size = stratum["pairs"]
        for report in stratum["arms"].values():
            assert report["pair_wins"] + report["pair_losses"] + report["pair_ties"] == size
            assert near((report["pair_wins"] + .5 * report["pair_ties"]) / size, report["balanced_accuracy"])
            assert report["entailment_rows"] == report["neutral_rows"] == size
    assert paired["all"]["arms"]["hypothesis_only_difference"]["pair_ties"] == 13
    interval = data["paired_development"]["component_bootstrap"]["pointwise_contrast_intervals"]
    rank_interval = interval["train_fitted_paired_contrast_minus_deterministic_jaccard_difference"]
    for metric in ("balanced_accuracy", "nll"):
        low, high = rank_interval[metric]["percentile_95_interval"]
        assert low < 0 < high
    print("Independent aggregate consistency, analytic intercept, reciprocal odds, role scope and intervals passed.")


if __name__ == "__main__":
    try:
        verify(json.loads(Path(sys.argv[1]).read_text()))
    except (AssertionError, KeyError, TypeError, IndexError, OSError, ValueError):
        sys.exit("Aggregate verification stopped")

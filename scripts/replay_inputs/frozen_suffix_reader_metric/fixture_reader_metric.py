"""Invented BF16 words, symmetric response parity and registered inference gates."""

from copy import deepcopy
import json
import math

import numpy as np
import torch

import age_dose_planner as parent
import reader_metric_physical as physical
import reader_metric_statistics as stats


def bf(first, second):
    return torch.tensor([[first, second]], dtype=torch.bfloat16)


def check_failure(fn, words):
    try:
        fn()
    except ValueError as exc:
        assert words in str(exc), exc
    else:
        raise AssertionError("incorrectly accepted invalid data")


def physical_fixture():
    base = {bank: {"removed": bf(0, 0), "sham": bf(.75, 0)} for bank in stats.BANKS}
    fitted_x = {bank: {"removed": bf(0, 0), "sham": bf(0, 2)} for bank in stats.BANKS}
    fitted_u = {bank: {"removed": bf(0, 0), "sham": bf(.5, 0)} for bank in stats.BANKS}
    linear = {"W": {"removed": bf(0, 0), "sham": bf(.5, 0)}}
    plan = physical.plan_article_fit(base, fitted_x, fitted_u, linear, expected_high=.5)
    assert plan.targets == {"high": .5, "low": .25} and all(plan.admission().values())
    assert torch.equal(plan.doses["high"].endpoints["X"]["W"]["removed"]["plus"], bf(0, .5))
    assert torch.equal(plan.doses["high"].endpoints["X"]["W"]["sham"]["minus"], bf(.75, -.5))
    assert torch.equal(plan.full_control["W"]["removed"], base["W"]["sham"])
    old_inputs = {arm: {64: {bank: {"removed": bf(0, 0), "sham": bf(.25, 0)} for bank in stats.BANKS},
                        256: fitted_u} for arm in parent.ARMS}
    old = parent.plan_age_transport(base, old_inputs)
    for bank in stats.BANKS:
        for host, sign in (("removed", "plus"), ("sham", "minus")):
            assert torch.equal(old.base_high[bank][host], plan.doses["high"].endpoints["B"][bank][host][sign])
    check_failure(lambda: physical.plan_article_fit(base, fitted_x, fitted_u, linear,
                                                    expected_high=math.nextafter(.5, math.inf)), "changed words")
    unusable = deepcopy(fitted_x)
    unusable["C"]["sham"] = unusable["C"]["removed"]
    stopped = physical.plan_article_fit(base, unusable, fitted_u, linear)
    assert not any(stopped.admission().values()) and not stopped.doses["high"].endpoints
    assert "zero_native_ray" in stopped.doses["high"].reason_codes

    stock = bf(0, 0)
    ray = torch.tensor([[1., 0.]], dtype=torch.float64)
    bad_midpoint = physical.audit_pair(stock, bf(1, .125), bf(-1, .125), ray, 1., high=True)
    assert bad_midpoint["reason_codes"] == ("midpoint_drift",) and bad_midpoint["midpoint_fraction"] == .125
    assert all(x["angle_cosine"] > .98 for x in bad_midpoint["signs"].values())
    asymmetric = physical.audit_pair(stock, bf(1, 1), bf(-1, 0), ray, 1., high=False)
    assert "sign_angle_mismatch" in asymmetric["reason_codes"] and "dose_error" in asymmetric["reason_codes"]
    edge = 1. + 2. ** -8
    adjacent = torch.tensor([math.nextafter(edge, -math.inf), edge, math.nextafter(edge, math.inf)], dtype=torch.float64)
    # Adjacent FP64 values round to the same FP32 word, but direct BF16 rounding distinguishes signs of the midpoint error.
    assert torch.unique(adjacent.float()).numel() == 1
    assert parent._round_binary64_to_bf16(adjacent).tolist() == [1., 1., 1. + 2. ** -7]


def scores(stock, odd, even):
    return {"stock": stock, "plus": stock + odd + even, "minus": stock - odd + even}


def cell(native_stock, shadow_stock, native_odd, shadow_odd, predicted_odd, even):
    stock, plus, minus = bf(.5, -.25), bf(1., -.234375), bf(0., -.234375)
    gradient = torch.tensor([[2 * predicted_odd, 64 * even]], dtype=torch.float64)
    return physical.decompose_cell(stock, plus, minus, gradient, scores(native_stock, native_odd, even),
                                   scores(shadow_stock, shadow_odd, even))


def parity_fixture():
    value = cell(-2., -1., .0625, .03125, .015625, .0078125)
    assert value["predicted"] == {"odd": .015625, "even": .0078125}
    assert value["native_minus_predicted"] == {"odd": .046875, "even": 0.}
    assert value["native_minus_shadow"]["odd"] + value["shadow_minus_predicted"]["odd"] == .046875
    zero = cell(-2., -1., 0., 0., 0., 0.)
    assert zero["signed_gradient_cosine"] is None and zero["gradient_rms_dual"] == 0.
    first = torch.tensor([[2., 3.]])
    second = torch.tensor([[-3., 1.]])
    split = physical.bank_coordinate_split(first, second, torch.tensor([[1., 7.]]), torch.tensor([[2., 3.]]))
    assert split["specificity"] == 26. and split["specificity"] == split["covector"] + split["direction"]
    two_hosts = {"odd": torch.tensor([[.125, .25]]).numpy(), "even": torch.tensor([[.25, -.125]]).numpy()}
    # R receives positive sign, S negative. Averaging raw odd pieces alone omits the differing even terms.
    assert stats._edge_readout(two_hosts).item() == .375


def fixture_records(roster, seal, *, precision_cancel=False, weak_base=False):
    arms = {"X": {"W": .09375, "C": .015625}, "U": {"W": .03125, "C": .015625}, "B": {"W": .0625, "C": .015625}}
    records = {}
    for seed in stats.SEEDS:
        out = records[seed] = []
        for ordinal, article in enumerate(seal["admitted_ids"]["high"]):
            rows = {"id": article, "doses": {}, "full_control": {
                "W": {"removed": -1.5, "sham": -2.5}, "C": {"removed": -1.875, "sham": -2.125}}}
            require_low = seal["passed"]["low"] and article in seal["admitted_ids"]["low"]
            for dose in (("high", "low") if require_low else ("high",)):
                by_direction = rows["doses"][dose] = {}
                for name, banks in arms.items():
                    by_direction[name] = {}
                    for bank, base_odd in banks.items():
                        by_direction[name][bank] = {}
                        for host in stats.HOSTS:
                            odd = base_odd + (ordinal % 4) / 1024 if bank == "W" else base_odd
                            if weak_base and name == "B":
                                odd = .015625
                            odd *= 1. if dose == "high" else .5
                            even = .0078125 if host == "removed" and bank == "W" and name != "B" else 0.
                            shadow = odd + .125 if precision_cancel and name == "X" and bank == "W" else odd
                            by_direction[name][bank][host] = cell(-2., -1.75, odd, shadow, odd, even)
            out.append(rows)
    return records


def score_fixture():
    roster = [{"id": f"{i + 1:064x}", "width": 3072 if i < 8 else 8192 - 64} for i in range(16)]
    flags = {seed: {row["id"]: {"high": i != 0, "low": i not in {1, 2}} for i, row in enumerate(roster)} for seed in stats.SEEDS}
    seal = stats.seal_rosters(roster, flags)
    assert seal["counts_by_width"]["high"] == {"2k-4k": 7, "4k-8k": 8}
    assert seal["counts_by_width"]["low"] == {"2k-4k": 5, "4k-8k": 8}
    assert seal["passed"] == {"high": True, "low": False}
    records = fixture_records(roster, seal)
    report = stats.summarize(roster, seal, records)
    assert report == stats.summarize(roster, seal, records)
    assert report["decision"]["first_order_account_passed"]
    assert report["primary_high"]["native"]["mean"] == .0625
    assert report["positive_controls"]["full"]["W_minus_C"]["mean"] == .375
    high_paths = report["dose_results"]["high"]["paths"]
    assert high_paths["native"]["X"]["one_edge"]["W"]["mean"] > high_paths["native"]["X"]["odd"]["W"]["mean"]
    assert set(report["dose_results"]) == {"high"}
    encoded = json.dumps(report, allow_nan=False)
    assert all(row["id"] not in encoded for row in roster)
    assert "admitted_ids" not in encoded

    cancelled = stats.summarize(roster, seal, fixture_records(roster, seal, precision_cancel=True))
    assert cancelled["primary_high"]["native_minus_predicted"]["mean"] == 0.
    assert cancelled["primary_high"]["shadow_minus_predicted"]["mean"] == .125
    assert not cancelled["decision"]["first_order_account_passed"]
    assert cancelled["decision"]["status"] == "finite_or_precision_remainder_not_bounded"
    no_control = stats.summarize(roster, seal, fixture_records(roster, seal, weak_base=True))
    assert no_control["decision"]["native_gap_passed"] and not no_control["decision"]["matched_control_calibrated"]
    assert no_control["decision"]["status"] == "positive_native_gap_without_control_calibration"

    wrong_dose = deepcopy(records)
    wrong_dose[stats.SEEDS[0]][0]["doses"]["low"] = wrong_dose[stats.SEEDS[0]][0]["doses"]["high"]
    check_failure(lambda: stats.summarize(roster, seal, wrong_dose), "sealed article or dose roster")
    wrong_order = deepcopy(records)
    wrong_order[stats.SEEDS[0]].reverse()
    check_failure(lambda: stats.summarize(roster, seal, wrong_order), "sealed article or dose roster")
    wrong_stock = deepcopy(records)
    wrong_stock[stats.SEEDS[-1]][0]["doses"]["high"]["X"]["W"]["removed"] = cell(-2., -1.5, 0., 0., 0., 0.)
    check_failure(lambda: stats.summarize(roster, seal, wrong_stock), "host stock")
    wrong_full = deepcopy(records)
    wrong_full[stats.SEEDS[-1]][0]["full_control"]["W"]["removed"] -= .125
    check_failure(lambda: stats.summarize(roster, seal, wrong_full), "full residual control differed")
    wrong_remainder = deepcopy(records)
    wrong_remainder[stats.SEEDS[-1]][0]["doses"]["high"]["X"]["W"]["removed"]["native_minus_shadow"]["odd"] = .1
    check_failure(lambda: stats.summarize(roster, seal, wrong_remainder), "reported path remainder")

    for row in roster:
        flags[stats.SEEDS[-1]][row["id"]]["low"] = True
    both = stats.seal_rosters(roster, flags)
    assert not both["passed"]["low"]  # Two other fixed fits still reject the two shorter articles.
    for row in roster:
        for seed in stats.SEEDS:
            flags[seed][row["id"]]["low"] = True
    both = stats.seal_rosters(roster, flags)
    assert both["passed"]["low"]
    measured = stats.summarize(roster, both, fixture_records(roster, both))
    assert measured["primary_high"] == report["primary_high"]
    assert measured["dose_results"]["low"]["primary_contrast_descriptive_pointwise"]["native"]["mean"] == .03125

    widths = (np.arange(7), np.arange(7, 15))
    values = np.repeat(np.arange(15, dtype=float)[:, None], len(stats.SEEDS), axis=1)
    primary = {key: values * (1. if i % 2 else -.5) for i, key in enumerate(stats.PRIMARY)}
    envelope, adjusted_critical = stats._simultaneous(primary, widths, stats.draws_by_width(widths))
    assert envelope["predicted"]["mean"] == .5 * (3. + 10.5) != values.mean()
    assert envelope["native"]["paired_simultaneous_ci95"][0] < envelope["native"]["mean"]
    assert envelope["predicted"]["paired_simultaneous_ci95"][1] > envelope["predicted"]["mean"]
    assert adjusted_critical > 0. and all(item["bootstrap_sd"] > 0. for item in envelope.values())


if __name__ == "__main__":
    torch.set_num_threads(1)
    physical_fixture()
    parity_fixture()
    score_fixture()
    print("invented bidirectional geometry and paired-reader fixtures passed")

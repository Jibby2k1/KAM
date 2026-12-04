"""Generated scalar-only replay of the shared-ray engineering envelope."""

from copy import deepcopy
import json
import sys

from reader_metric_statistics import REMAINDERS, score_edges

from engineering_statistics import ARMS, BANKS, HOSTS, SEEDS, reduce_engineering


def cell(stock, odd, outside, *, native_offset=0.):
    values = {path: score_edges({"stock": stock, "plus": stock + odd + offset,
                                 "minus": stock - odd - offset})
              for path, offset in (("native", native_offset), ("shadow", 0.))}
    values["predicted"] = {"odd": odd, "even": 0.}
    for name, (a, b) in REMAINDERS.items():
        values[name] = {part: values[a][part] - values[b][part] for part in ("odd", "even")}
    values.update(gradient_rms_dual=1., signed_gradient_cosine=odd, issued_odd_rms=1., issued_midpoint_rms=0.,
                  inside_signed_vjp=odd - outside, outside_signed_vjp=outside, outside_bound=abs(outside))
    return values


def manufactured():
    cohorts = {}
    for fit, seed in enumerate(SEEDS):
        rows = cohorts[seed] = []
        for article in range(16):
            slopes, geom = {}, {}
            for g, bank in enumerate(BANKS):
                full = (.125 if g else .25) + (article % 4 + fit) / 128.
                span = full / 2.
                slopes[bank] = dict(zip(ARMS, (full * .625, span * .125, span * .625,
                                               span * .125, -span * .125, span, full), strict=True))
                geom[bank] = {"ideal_full_gain": full, "ideal_span_gain": span,
                              "same_radius_span_fraction": .5, "shared_gradient_norm": full,
                              "shared_projected_gradient_norm": span, "signed_projected_u_alignment": .125,
                              "ideal_signed_by_arm": slopes[bank]}
            arms = {}
            for arm in ARMS:
                arms[arm] = {}
                for bank in BANKS:
                    odd = slopes[bank][arm]
                    # Large intended full-space contribution must not be called leakage.
                    arms[arm][bank] = {name: cell(-1. - .125 * h, odd, odd / 2. if arm == "oracle_full" else 0.)
                                       for h, name in enumerate(HOSTS)}
            controls = {"full": {"W": {"removed": .25, "sham": -.25}, "C": {"removed": .0625, "sham": 0.}},
                        "matched_high": {"W": {"removed": .0625, "sham": -.03125},
                                         "C": {"removed": 0., "sham": -.03125}}}
            width = 3072 if article % 2 else 5120
            rows.append({"id": f"{93 + article:064x}", "width": width, "arms": arms, "geometry": geom,
                         "controls": controls})
    return cohorts


def reject(rows, message):
    try:
        reduce_engineering(rows)
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f"invalid tape accepted: {message}")


def main():
    rows = manufactured()
    report = reduce_engineering(rows)
    raw = json.dumps(report, sort_keys=True, allow_nan=False)
    assert raw == json.dumps(reduce_engineering(deepcopy(rows)), sort_keys=True, allow_nan=False)
    assert all(row["id"] not in raw for row in rows[SEEDS[0]])
    assert "torch" not in sys.modules
    assert list(report["articles_by_width"].values()) == [8, 8]
    assert all(report["decision"]["engineering_oracle_contrast_supported"].values())
    assert report["decision"]["held_confirmation_authorized"] is False
    assert report["decision"]["native_assay_calibrated"]
    assert report["positive_controls"]["full"]["W_minus_C"]["mean"] == .21875
    assert report["positive_controls"]["matched_high"]["W_minus_C"]["mean"] == .03125
    assert report["oracle_W_readout_checks"]["ideal_span_over_full"]["mean"] == .5
    native = report["primary_native_W"]["oracle_full_minus_span"]
    assert native["bootstrap_sd"] > 0. and native["paired_simultaneous_ci95"][0] > 0.
    assert report["paired_pointwise_contrasts"]["oracle_full_minus_span"]["native"]["W_minus_C"]["mean"] == .0625
    assert report["numerical_W_checks"]["oracle_full_minus_span.projection_lattice_vjp"]["mean"] == 0.
    assert "oracle_full.absolute_W_lattice_vjp" not in report["numerical_W_checks"]

    # A common signed perturbation may vanish in the contrast. Its absolute per-arm leakage still blocks attribution.
    large = deepcopy(rows)
    for fit_rows in large.values():
        for row in fit_rows:
            for arm in ("oracle_span", "projected_u"):
                for host in HOSTS:
                    result = row["arms"][arm]["W"][host]
                    original = result["predicted"]["odd"]
                    outside = .03125 if host == "removed" else -.03125
                    result.update(inside_signed_vjp=original - outside, outside_signed_vjp=outside,
                                  outside_bound=abs(outside))
    uncalibrated = reduce_engineering(large)
    assert not any(uncalibrated["decision"]["engineering_oracle_contrast_supported"].values())
    assert not uncalibrated["decision"]["arm_lattice_below_equivalence"]["oracle_span"]
    assert uncalibrated["numerical_W_checks"]["oracle_full_minus_span.projection_lattice_vjp"]["mean"] == 0.

    fail_control = deepcopy(rows)
    for fit_rows in fail_control.values():
        for row in fit_rows:
            row["controls"]["matched_high"]["W"] = row["controls"]["matched_high"]["C"].copy()
    assert not reduce_engineering(fail_control)["decision"]["native_assay_calibrated"]
    invalid = deepcopy(rows)
    invalid[SEEDS[0]][0]["arms"]["oracle_span"]["W"]["removed"]["outside_bound"] = -.03125
    reject(invalid, "exceeds its certified bound")
    invalid = deepcopy(rows)
    invalid[SEEDS[0]][0]["geometry"]["C"]["same_radius_span_fraction"] = .7
    reject(invalid, "failed identity")
    invalid = deepcopy(rows)
    invalid[SEEDS[0]][0]["arms"]["natural_x"]["W"]["removed"]["native"]["odd"] += .03125
    reject(invalid, "contrast failed arithmetic")
    invalid = deepcopy(rows)
    invalid[SEEDS[1]][0]["id"], invalid[SEEDS[1]][2]["id"] = invalid[SEEDS[1]][2]["id"], invalid[SEEDS[1]][0]["id"]
    reject(invalid, "roster order")
    invalid = deepcopy(rows)
    invalid[SEEDS[1]].pop()
    reject(invalid, "all 16")
    print("generated complete-roster, shared-ray, arithmetic, bootstrap and leakage checks passed")


if __name__ == "__main__":
    main()

"""Independent generated-only factorial, arithmetic and key-custody fixtures."""

import argparse
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

import grade_e654 as g


def pin(label):
    return sha256(label.encode("ascii")).hexdigest()


def visible_cases(role):
    families = g.ROLE_FAMILIES[role]
    truth = np.empty((families, 2, 2, 2, 2), dtype=np.int8)
    strata = g.independently_registered_strata(role)
    owner, worker = [], []
    for f, l, m, q, w in product(range(families), range(2), range(2), range(2), range(2)):
        address = {"family": pin(f"generated-{role}-{f}"), "layout": g.LAYOUTS[l],
                   "mirror": g.base.MIRRORS[m], "query": g.QUERIES[q], "world": w}
        tokens = [0] * 68
        menu = (19, 23)
        for position, candidate in zip((48 + 7*l, 50 + 7*l), menu if m == 0 else menu[::-1], strict=True):
            tokens[position] = candidate
        target = (f % 2) ^ q ^ w
        truth[f, l, m, q, w] = target
        worker.append(address | {"tokens": tokens})
        owner.append(address | {"target_token_id": menu[target], "other_token_id": menu[1-target],
                                "stratum": [int(x) for x in strata[f]]})
    return truth, strata, worker, owner


def render_fixture_values(role, truth):
    array = np.zeros(g.shape(role), dtype="<f4")
    stock = np.full(truth.shape, 8, dtype="<f4")
    stock[0, 0, 0, 0, 0] = 0
    np.put_along_axis(array[0], truth[..., None], stock[..., None], axis=-1)
    if role == "commissioning":
        return array
    # Table order is fixed semantic MM, MN, NM, NN. The late band must reverse both
    # physical indices to recover this order. World and mirror offsets do not cancel identically per view.
    semantic = np.array([[[5, 1, 2, 2], [6, 0, 3, 1]],
                         [[8, 2, 3, 0], [4, 0, 2, 1]]], dtype="<f4")
    families = truth.shape[0]
    for f, l, m, q, w, a in product(range(families), range(2), range(2), range(2), range(2), range(4)):
        band, actual_source = divmod(a, 2)
        cell = 2 * (l != band) + (actual_source != band)
        jitter = ((f % 5) - 2) / 4 if cell % 2 == 0 else 0
        effect = semantic[band, q, cell] + jitter + m/4 - w/2
        array[a + 1, f, l, m, q, w, truth[f, l, m, q, w]] = stock[f, l, m, q, w] - effect
    return array


def rational_reference(array, truth):
    """Independent nested loops in Fraction units, including every family and query."""
    per_family = []
    for f in range(len(truth)):
        exact = {}
        for b, q, r, d in product(range(2), repeat=4):
            layout = b if r == 0 else 1-b
            source = b if d == 0 else 1-b
            items = []
            for mirror, world in product(range(2), repeat=2):
                target = truth[f, layout, mirror, q, world]
                ref, edited = (array[a, f, layout, mirror, q, world] for a in (0, 1 + 2*b + source))
                items.append(Fraction(float(ref[target])) - Fraction(float(ref[1-target])) -
                             Fraction(float(edited[target])) + Fraction(float(edited[1-target])))
            exact[b, q, "m_" + "MN"[r] + "MN"[d]] = sum(items) / 4
        columns = {}
        for band, query in product((None, 0, 1), repeat=2):
            wanted_b = (0, 1) if band is None else (band,)
            wanted_q = (0, 1) if query is None else (query,)
            suffix = ("" if band is None else ":" + g.LAYOUTS[band]) + ("" if query is None else ":" + g.QUERIES[query])
            cells = {}
            for name in ("m_MM", "m_MN", "m_NM", "m_NN"):
                cells[name] = sum(exact[b, q, name] for b, q in product(wanted_b, wanted_q)) / (len(wanted_b)*len(wanted_q))
            a, b, c, d = (cells[key] for key in ("m_MM", "m_MN", "m_NM", "m_NN"))
            result = cells | {"D": ((a-b)+(c-d))/2, "H": (a+b)/2 - (c+d)/2,
                              "I": ((a-b)-(c-d))/2, "d_M": a-b, "d_N": c-d, "old_diagonal": a-d}
            for key, v in result.items():
                columns[key + suffix] = v
        columns.update({"-H": -columns["H"], "-I": -columns["I"], "1/2+I": Fraction(1,2)+columns["I"],
                        "1/2-I": Fraction(1,2)-columns["I"], "1-D": 1-columns["D"]})
        per_family.append(columns)
    return per_family


def safe_write(path, value):
    payload = value if type(value) is bytes else g.canonical(value)
    path.write_bytes(payload)
    path.chmod(0o600)
    return sha256(payload).hexdigest()


def good_dose(role):
    n = g.ROLE_FAMILIES[role]
    total = n * 112

    def counts(number):
        return {"pairs_total": number, "matched_positive_pairs": number,
                "zero_original_cap_pairs": 0, "renderer_miss_pairs": 0}

    def moment(value):
        return {"count": n * 56, "min": value, "mean": value, "max": value}

    lanes = {}
    for recipient, band in product(g.LAYOUTS, repeat=2):
        lanes[f"{recipient}:{band}"] = {"layout": recipient, "position": band, "rows_per_source": n * 56,
            "fragment": "menu" if recipient == band else "neutral",
            "sources": {source: {"original_source_norm": moment(2.), "issued_norm": moment(1.),
                                 "alpha": moment(.5), "direction_cosine": moment(1.), "radial_dot": moment(-.25)}
                        for source in g.LAYOUTS}}
    return counts(total) | {
        "by_absolute_coordinate": {p: counts(n*8) for p in g.COORDINATES},
        "by_source_stratum": {cell: counts(n//8*112) for cell in g.CELLS},
        "target_percent_counts": {"100": total, "97": 0, "94": 0, "90": 0},
        "by_layout_position": lanes, "source_stratum_order_sha256":
        g.ordered_stratum_digest(g.independently_registered_strata(role)),
        "cohort_sha256": pin("generated-dose"), "renderer_evaluations": 2*total,
        "fallback_direction_searches": 0, "source_direction_similarity": {
            "defined_groups": total, "positive_high_cosine_groups": total//2,
            "negative_high_cosine_groups": total//4, "undefined_original_zero_groups": 0},
        "engagement": {"minimum_coordinate_fraction": [95, 100], "minimum_stratum_fraction": [90, 100],
            "each_coordinate_pass": True, "each_stratum_pass": True, "pass": True},
        "checks": {"matched_issued_writes": 4*total, "simultaneous_noop_issued_writes": 0,
            "maximum_cross_ratio_squared_ceiling_1e9": 1_000_000_000,
            "minimum_direction_cosine_squared_floor_1e9": 1_000_000_000,
            "maximum_same_source_chord_over_target_squared_ceiling_1e9": 0,
            "same_source_alpha_shared_across_recipients": True, "all_exact_issued_writes_rechecked_before_scoring": True},
    }


def projection_inputs(role):
    count = g.ROLE_FAMILIES[role]
    timing = dict(zip(g.base.TIMING_FIELDS, (10., 8., 4., .11, .04), strict=True))
    matching = {"measured_total_s": .05 * count, "max_family_s": .1,
                "projected_assessment_matching_s": 12.8}
    return timing, matching


def inputs(directory, array, role, physical=None):
    args = SimpleNamespace(role=role, stage_sha256=pin("mock-stage"), source_sha256=pin("mock-source"),
                           worker_sha256=pin("mock-worker"), owner_receipt_sha256=pin("mock-local-owner"),
                           tokenizer=directory/"absent-tokenizer", owner=directory/"absent-owner", scores=directory,
                           commissioning_grade_sha256=pin("mock-commission") if role=="assessment" else None)
    worker = {"study": g.STUDY, "role": role, "source_sha256": args.source_sha256,
              "prompt_sha256": pin("mock-prompts"), "family_roster_sha256": pin("mock-roster"),
              "protocol_sha256": g.PROTOCOL, "registration_sha256": g.REGISTRATION,
              "e644_grade_sha256": g.E644, "commissioning_grade_sha256": args.commissioning_grade_sha256}
    plan, dose = g.call_plan(role), good_dose(role)
    timing, matching = projection_inputs(role)
    tally = dict.fromkeys(g.base.CANARY_FIELDS, 128)
    cap, tech_peak, peak = 95 * 2**30, 10 * 2**30, 20 * 2**30
    n = g.ROLE_FAMILIES[role]
    arms = list(g.ARMS[:array.shape[0]])
    if physical is None:
        common = g.physical_common(args, worker)
        technical = common | {
            "status": "technical-pass", "arms": arms, "geometry": g.base.GEOMETRY, "full_logit_canaries": tally,
            "cross_query_prefix_pairs": n*8, "cross_layout_prefix_pairs": n*8,
            "all_host_issued_and_off_band_bits_checked": True, "layer": 16, "mask_sha256": g.base.causal_mask_hash(),
            "call_plan": plan, "timing": timing, "matching_timing": matching,
            "assessment_projected_seconds": g.projection(timing, matching, role), "effective_reserved_cap_bytes": cap,
            "technical_peak_reserved_bytes": tech_peak, "tf32": False, "full_vocab_or_hidden_archived": False,
            "dose": dose,
        }
        out = g.BytesIO()
        np.savez(out, menu_logits=array)
        content = out.getvalue()
        args.menu_logits_sha256 = safe_write(directory/"compact.private.npz", content)
        args.technical_sha256 = safe_write(directory/"technical.safe.json", technical)
        score = common | {"status": "complete-keyless-compact-score", "technical_sha256": args.technical_sha256,
            "arms": arms, "axes": g.base.AXES, "candidate_column_order": "ascending-token-id",
            "score_calls": plan["score_b8"], "total_b8_calls": plan["total_planned_b8"], "elapsed_seconds": 55.,
            "peak_reserved_bytes": peak, "full_vocab_or_hidden_archived": False,
            "compact": {"file": "compact.private.npz", "bytes": len(content), "sha256": args.menu_logits_sha256,
                        "arrays": {"menu_logits": {"dtype": "<f4", "shape": list(array.shape)}}}}
        args.score_sha256 = safe_write(directory/"score.safe.json", score)
    else:
        args.output = directory
        common = physical.common_card(args, worker, g.base.RUNTIME, args.commissioning_grade_sha256)
        assert common == g.physical_common(args, worker) and physical.call_plan(role) == plan
        technical = physical.technical_card(common, tally, dose, timing, matching, cap, tech_peak)
        args.technical_sha256 = safe_write(directory/"technical.safe.json", technical)
        calls = SimpleNamespace(counts={"score_b8": plan["score_b8"]}, total=lambda: plan["total_planned_b8"])
        physical.publish(args, common, args.technical_sha256, array, calls, 55., peak)
        score = json.loads((directory/"score.safe.json").read_bytes())
        args.score_sha256 = sha256((directory/"score.safe.json").read_bytes()).hexdigest()
        args.menu_logits_sha256 = score["compact"]["sha256"]
    return args, worker, technical, score


class MockOwner:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def load_owner(self, *args, **kwargs):
        assert len(args) == 5 and set(kwargs) == {"tokenizer_dir"}
        self.calls += 1
        return {}, self.rows


def science_check():
    truth, strata, _, _ = visible_cases("assessment")
    array = render_fixture_values("assessment", truth)
    _, integer, denom = g.base.signs_and_margins(array, truth, True)
    examined = g.crossed_columns(integer, denom)
    expected = rational_reference(array, truth)
    assert all(set(row) == set(examined) for row in expected)
    for f, row in enumerate(expected):
        for name, value in row.items():
            assert Fraction(examined[name][f], 32 * denom) == value, name
    report = g.scientific("assessment", array, truth, strata)
    assert report["stock_strict_both_layout_all_sixteen"] == 127
    assert set(report["registered_one_sided_bounds"]) == set(g.BOUND_NAMES)
    assert set(report["descriptive_paired_estimates"]) == set(examined)
    assert report["decision"]["practical_positive_source_direction"] and report["decision"]["positive_source_direction_in_both_recipients"]
    assert report["decision"]["practical_recipient_by_direction_positive_I"]
    assert not report["decision"]["excludes_one_logit_pooled_source_direction_at_this_dose"]
    assert not report["decision"]["interaction_equivalent_within_half_logit"]
    for key in g.BOUND_NAMES:
        assert Fraction(report["registered_one_sided_bounds"][key]["mean_exact"]) == sum(row[key] for row in expected)/len(expected)
    assert report["raw_menu_counts"]["baseline"]["both_layouts"]["tie_views"] == 1

    # No observed numbers are needed for the exact registered boundaries.
    zero = dict.fromkeys(g.BOUND_NAMES, Fraction(0))
    means, lower = dict(zero), dict(zero)
    means["D"] = 1
    lower.update({"D": Fraction(1, 16), "D:factual": Fraction(1, 16),
                  "D:alternate": Fraction(1, 16), "d_M": Fraction(1, 8), "d_N": Fraction(1, 16)})
    got = g.effect_decisions(means, lower, True)
    assert got["practical_positive_source_direction"] and got["positive_source_direction_in_both_recipients"]
    lower["D:alternate"] = 0
    assert not g.effect_decisions(means, lower, True)["practical_positive_source_direction"]
    means["I"] = Fraction(-1, 2)
    lower["-I"] = Fraction(1, 32)
    assert g.effect_decisions(means, lower, True)["practical_recipient_by_direction_negative_I"]
    means["I"], means["D"] = Fraction(0), Fraction(7, 8)
    lower.update({"1/2+I": Fraction(1, 16), "1/2-I": Fraction(1, 16), "1-D": Fraction(1, 16)})
    assert g.effect_decisions(means, lower, True)["interaction_equivalent_within_half_logit"]
    assert g.effect_decisions(means, lower, True)["excludes_one_logit_pooled_source_direction_at_this_dose"]
    assert not any(v for k, v in g.effect_decisions(means, lower, False).items() if k != "pooled_D_at_least_one_logit")
    assert g.base.quantile([1, 3, 4], Fraction(1, 240)) == Fraction(61, 60)
    return len(examined)*len(expected)


def exact_extreme_bootstrap():
    roster = g.base.validate_truth("assessment", *visible_cases("assessment")[:2])
    wide = np.array([[(-1)**i * (1 << 210) + i, i*i] for i in range(128)], dtype=object)
    draws = g.bootstrap(roster, wide)
    rng = np.random.Generator(np.random.PCG64(649109))
    raw = rng.integers(0, 16, size=(258, 8, 16), dtype=np.int64)
    for which in (0, 17, 255, 256, 257):
        indices = [roster[s, k] for s, positions in enumerate(raw[which]) for k in positions]
        expected = [sum(wide[i, j] for i in indices) for j in range(2)]
        assert list(draws[which]) == expected
    return len(draws)


def ingress_check(physical=None):
    rejected = 0
    truth, strata, worker_rows, owner_rows = visible_cases("commissioning")
    array = render_fixture_values("commissioning", truth)
    with tempfile.TemporaryDirectory(prefix="e654-generated-grade-") as scratch:
        root = Path(scratch).resolve()
        args, worker, tech, score = inputs(root, array, "commissioning", physical)
        owner = MockOwner(owner_rows)
        valid = g.grade_with_owner(args, owner, worker, worker_rows)
        assert owner.calls == 1
        assert valid["stock_strict_both_layout_all_sixteen"] == 63
        assert valid["role"] == "commissioning" and valid["assessment_engineering_fit"]
        assert valid["source_stratum_order_sha256"] == g.ordered_stratum_digest(strata)
        g.commissioning_gate(valid, args.stage_sha256, args.source_sha256)
        for key in ("technical_pass", "stock_pass", "assessment_engineering_fit", "complete"):
            flag = valid | {key: False}
            try:
                g.commissioning_gate(flag, args.stage_sha256, args.source_sha256)
            except g.base.Rejected:
                rejected += 1
            else:
                raise AssertionError("accepted invalid commissioning")
        good_tech_sha, good_score_sha = args.technical_sha256, args.score_sha256

        def reject():
            nonlocal rejected
            try:
                g.grade_with_owner(args, owner, worker, worker_rows)
            except (g.base.Rejected, OSError):
                assert owner.calls == 1
                rejected += 1
            else:
                raise AssertionError("owner key opened before failed score authentication")

        for guard, invalid in (("maximum_same_source_chord_over_target_squared_ceiling_1e9", 40_000_001),
                               ("maximum_cross_ratio_squared_ceiling_1e9", 1_020_100_001),
                               ("minimum_direction_cosine_squared_floor_1e9", 960_399_999),
                               ("same_source_alpha_shared_across_recipients", False),
                               ("matched_issued_writes", 1)):
            edited = deepcopy(tech)
            edited["dose"]["checks"][guard] = invalid
            args.technical_sha256 = safe_write(root/"technical.safe.json", edited)
            reject()
        changed_tec = deepcopy(tech)
        changed_tec["dose"]["source_stratum_order_sha256"] = pin("unregistered-strata")
        args.technical_sha256 = safe_write(root/"technical.safe.json", changed_tec)
        reject()
        changed_tec = deepcopy(tech)
        changed_tec["dose"]["by_layout_position"]["late:early"]["sources"]["early"]["alpha"]["mean"] = .49
        args.technical_sha256 = safe_write(root/"technical.safe.json", changed_tec)
        reject()
        changed_tec = deepcopy(tech)
        changed_tec["timing"]["worst_edited_score_b8_s"] = 100.
        changed_tec["assessment_projected_seconds"] = g.projection(
            changed_tec["timing"], changed_tec["matching_timing"], args.role)
        args.technical_sha256 = safe_write(root/"technical.safe.json", changed_tec)
        reject()
        assert safe_write(root/"technical.safe.json", tech) == good_tech_sha
        args.technical_sha256 = good_tech_sha
        edited = deepcopy(score)
        edited["axes"]["world"] = [1, 0]
        args.score_sha256 = safe_write(root/"score.safe.json", edited)
        reject()
        assert safe_write(root/"score.safe.json", score) == good_score_sha
        args.score_sha256 = good_score_sha
        original = (root/"compact.private.npz").read_bytes()
        corrupt = original[:-1] + bytes([original[-1] ^ 1])
        safe_write(root/"compact.private.npz", corrupt)
        reject()
        safe_write(root/"compact.private.npz", original)
        forged = deepcopy(score)
        forged["compact"]["arrays"]["menu_logits"]["dtype"] = "<f8"
        args.score_sha256 = safe_write(root/"score.safe.json", forged)
        reject()
        assert owner.calls == 1
    return rejected


def five_arm_ingress(physical=None):
    truth, _, _, _ = visible_cases("assessment")
    array = render_fixture_values("assessment", truth)
    with tempfile.TemporaryDirectory(prefix="e654-generated-five-arm-") as scratch:
        root = Path(scratch).resolve()
        args, worker, tech, score = inputs(root, array, "assessment", physical)
        loaded, tech_readback, score_readback = g.admit_scores(args, worker)
        assert np.array_equal(loaded.view("<u4"), array.view("<u4"))
        assert tech_readback["call_plan"]["total_planned_b8"] == 1664
        assert score_readback["arms"] == list(g.ARMS)
        assert score_readback["score_calls"] == 1280 and score_readback["total_b8_calls"] == 1664
        assert len(score["arms"]) == 5 and tech["assessment_projected_seconds"] < 1800
    return list(array.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-check-worker", action="store_true")
    args = parser.parse_args()
    if args.cross_check_worker:
        import run_e654 as publisher
    else:
        publisher = None
    safe = {"generated_only": True, "fraction_family_contrasts": science_check(),
            "full_range_bootstrap_draws": exact_extreme_bootstrap(),
            "pre_key_negative_fixtures": ingress_check(publisher),
            "five_arm_compact_readback_shape": five_arm_ingress(publisher),
            "actual_publisher_cross_check_requested": args.cross_check_worker}
    print(json.dumps(safe, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()

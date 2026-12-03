"""Independent synthetic E663 grade, exact arithmetic and sealed publisher compatibility."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import grade_e663 as grade
import run_e663 as worker_run
import science_e663 as science
import source_e663 as source


def stub_pin(name):
    return sha256(("generated-e663-grade|" + name).encode("ascii")).hexdigest()


def pack_margin(value, target):
    """Encode fixture-only exactly represented margin; no expected-value use of grader decoder."""
    signed = np.where(target == 0, value, -value).astype("<f4")
    binary = signed.view("<u4")
    assert not (binary & 65535).any()
    binary = (binary >> 16).astype("<u2")
    zero = np.zeros(binary.shape, dtype="<u2")
    return np.stack([binary, zero], axis=-1)


def blinded_rows(role):
    families = source.family_ids(role)
    _, _, strata = grade.roster(role)
    target = np.empty((len(families), 2, 2, 2, 2), dtype=np.int8)
    prompts, keys = [], []
    for f, family in enumerate(families):
        for l, m, q, w in product(range(2), repeat=4):
            row = {"family": family, "layout": grade.base.LAYOUTS[l], "mirror": grade.base.MIRRORS[m],
                   "query": grade.base.QUERIES[q], "world": w}
            tokens = [1] * 68
            left, right = grade.base.GEOMETRY["menu_coordinates"][grade.base.LAYOUTS[l]]
            tokens[left], tokens[right] = ((45, 47) if m == 0 else (47, 45))
            direction = q ^ w ^ (f % 2)
            target[f, l, m, q, w] = direction
            prompts.append(row | {"tokens": tokens})
            keys.append(row | {"target_token_id": (45, 47)[direction], "other_token_id": (47, 45)[direction],
                               "stratum": list(map(int, strata[f]))})
    return prompts, keys, target, strata


def synthetic_packet(role, target):
    n = len(target)
    raw = np.array([pack_margin(2., target)])
    if role == "commissioning":
        return {"raw_words": raw}
    edited = np.empty((9, *raw.shape[1:]), dtype="<u2")
    edited[0] = raw[0]
    for band, dose in product(range(2), range(4)):
        endpoint = np.empty_like(target, dtype="<f4")
        endpoint[:, band] = 2. - (0.5, 1., 2., 4.)[dose]
        endpoint[:, band ^ 1] = 2. - (0.25, 0.5, 0.75, 1.)[dose]
        edited[1 + 4*band + dose] = pack_margin(endpoint, target)
    ptr = np.arange(2*n + 1, dtype="<i8") * 2
    depth = np.full(2*n, 2, dtype="<u2")
    membership = np.zeros((4*n, 32), dtype="u1")
    membership[0::2, 0], membership[1::2, 0] = 3, 4
    weighted = np.stack((pack_margin(-1., target), pack_margin(1., target)), axis=2).reshape(4*n, 2, 2, 2, 2)
    return {"raw_words": edited, "weighted_words": weighted, "support_indptr": ptr,
            "denominator_exponent": depth, "basis_membership": membership}


def dose_fixture(role, packet):
    n = science.ROLES[role]
    band_n, cell_n = 8*n, 2*n
    raw_rows, weighted_rows, joint = {}, {}, {}
    for key in (*grade.base.LAYOUTS, *grade.CELLS):
        count = band_n if key in grade.base.LAYOUTS else cell_n
        row = {"covered": count, "qualified": count}
        raw = row | {"zero": 0, "signed_zero_only": 0, "endpoint_signed_zero_differences": 0}
        raw |= dict.fromkeys(grade.COLLISIONS | grade.RAW_RADIUS, 0)
        for name in ("menu", "neutral"):
            raw_rows[f"{key}:{name}"] = raw
        weighted_rows[key] = row | {"zero": 0, "signed_zero_only": 0,
                                    "expected_relative_square_ceiling_nano": 175,
                                    "maximal_relative_square_ceiling_nano": 200}
        joint[key] = row
    passes = {"by_position": True, "by_stratum": True, "pass": True}
    unmerged = 6*n
    merged = 4*n
    dose = {
        "raw_groups": raw_rows, "weighted_groups": weighted_rows, "joint_menu_groups": joint,
        "engagement": dict.fromkeys(("raw", "weighted", "joint"), passes), "complete_layouts": 2*n,
        "unmerged_states": unmerged, "merged_states": merged, "denominator_exponent_histogram": {"2": 2*n},
        "merged_support_histogram": {"2": 2*n}, "source_stratum_order_sha256": grade.roster(role)[1],
        "represented_state_plan_sha256": stub_pin("states" + role), "raw_wide_bands": 0,
        "weighted_wide_bands": 0, "host_and_issued_bits_prechecked": True,
        "every_coordinate_exact_centroid_and_partition_checked": True,
    }
    if role == "assessment":
        assert merged == len(packet["weighted_words"])
    return dose


def emitted(root, role, packet, dose, *, bad=None):
    root.mkdir(mode=0o700)
    stage, source_sha, worker_sha = (stub_pin(k) for k in ("stage", "source", "worker"))
    commission = None if role == "commissioning" else stub_pin("commission")
    worker = source.worker_receipt(role, stage, source_sha, commission, stub_pin("auth"), b"generated no text")
    args = SimpleNamespace(role=role, stage_sha256=stage, source_sha256=source_sha, worker_sha256=worker_sha,
                           commissioning_grade_sha256=commission, scores=root, output=root, owner=None,
                           owner_receipt_sha256=stub_pin("owner"), tokenizer=None)
    common = worker_run.common_card(args, worker, grade.base.RUNTIME, commission)
    calls = worker_run.Calls(role)
    calls.freeze(dose["merged_states"])
    for key, count in calls.plan.items():
        if key in calls.counts:
            calls.counts[key] = count
    calls.verify()
    timing = dict(zip(grade.TIMING, (2., 1., 0.02, 3., 0.01, 0.02), strict=True))
    metadata = grade.support_metadata_sha(packet) if role == "assessment" else stub_pin("metadata")
    tech = worker_run.technical_card(common, dict.fromkeys(grade.CANARIES, 128), dose, calls, timing,
                                     80 * 2**30, 35 * 2**30,
                                     {"compiler": "Generated CXX", "library_sha256": stub_pin("binary")}, metadata)
    assert tech["assessment_projected_seconds"] == grade.projection(timing, tech["weighted_projection_calls"], role)
    if bad == "mask":
        tech["mask_sha256"] = stub_pin("wrong mask")
    if bad == "geometry":
        tech["dose"]["engagement"] = {"raw": {"by_position": False, "by_stratum": True, "pass": False}}
    if bad == "commitment":
        corrupted = packet["basis_membership"].copy()
        corrupted[0, 0], corrupted[1, 0] = 5, 2
        packet = packet | {"basis_membership": corrupted}
    args.technical_sha256 = worker_run.inherited.write(root / "technical.safe.json", grade.canonical(tech))
    args.score_sha256 = worker_run.publish(args, common, args.technical_sha256, packet, calls, 75., 37 * 2**30)
    args.compact_sha256 = grade.base.doc(root / "score.safe.json", args.score_sha256, "fixture-score")["compact"]["sha256"]
    return args, worker


def mock_scope():
    with TemporaryDirectory() as directory:
        folder = Path(directory).resolve()
        summary = {}
        for role in ("commissioning", "assessment"):
            rows, keys, target, _ = blinded_rows(role)
            packet = synthetic_packet(role, target)
            count = Counter()

            def load_owner(*args, **kwargs):
                count["key_access"] += 1
                return None, keys

            owner = SimpleNamespace(load_owner=load_owner)
            for case in ("valid", "mask", "geometry") + (("commitment",) if role == "assessment" else ()):
                calls_before = count["key_access"]
                args, worker = emitted(folder / (role + case), role, packet, dose_fixture(role, packet), bad=case)
                if case != "valid":
                    try:
                        grade.grade_with_owner(args, owner, worker, rows)
                    except grade.base.Rejected as error:
                        reason = {"mask": "exact-pinned-mask-position-and-stock-physical-canaries",
                                  "geometry": "independent-registered-exact-engagement",
                                  "commitment": "exact-pre-score-basis-metadata-hash"}[case]
                        assert str(error) == reason
                    else:
                        raise AssertionError("bad sealed packet passed")
                    assert calls_before == count["key_access"]
                    continue
                result = grade.grade_with_owner(args, owner, worker, rows)
                assert count["key_access"] == calls_before + 1
                assert result["stock_strict_both_layout_all_sixteen"] == science.ROLES[role]
                if role == "commissioning":
                    grade.commissioning_gate(result, args.stage_sha256, args.source_sha256)
                    source.positive_commission(result, args.stage_sha256, args.source_sha256)
                    assert "decision" not in result and "registered_one_sided_bounds" not in result
                    bad_grade = result | {"stock_strict_both_layout_all_sixteen": 47}
                    try:
                        grade.commissioning_gate(bad_grade, args.stage_sha256, args.source_sha256)
                    except grade.base.Rejected:
                        pass
                    else:
                        raise AssertionError("subfloor mock commission admitted")
                    summary[role] = {"exact_source_and_owner_commissioning_gates_pass": True, "stock": 64}
                else:
                    decisions = result["decision"]
                    assert decisions["W"]["practical_positive"] and decisions["J"]["practical_negative"]
                    assert decisions["joint_near_midpoint_interpretation_admitted"]
                    assert result["registered_one_sided_bounds"]["W"]["mean_exact"] == "1"
                    assert result["registered_one_sided_bounds"]["J"]["mean_exact"] == "-1/2"
                    assert result["descriptive_paired_estimates"]["J-W"]["mean_exact"] == "-3/2"
                    assert result["descriptive_paired_estimates"]["A(1)"]["mean_exact"] == "4"
                    assert result["descriptive_paired_estimates"]["N(1)"]["mean_exact"] == "1"
                    assert result["menu_counts"]["raw_menu"]["1"]["all"]["donor_following_views"] == 2048
                    assert result["menu_counts"]["raw_neutral"]["1"]["all"]["correct_views"] == 2048
                    assert result["descriptive_mean_within_weighted_stencil_margin_variance_logits_squared"]["exact"] == "3/4"
                    summary[role] = {"raw_W": "1", "weighted_J": "-1/2", "J_minus_W": "-3/2",
                                     "weighted_margin_variance": "3/4", "fixed_gate_separately_passed": True}
        return summary | {"bad_technical_mask_stopped_before_key": True,
                          "inconsistent_geometry_stopped_before_key": True,
                          "valid_but_post_plan_mutated_bitmap_stopped_before_key": True}


def exact_arithmetic():
    maxfinite = 0x7F7F
    assert science.decode_integer(0x8000) == science.decode_integer(0) == 0
    assert science.decode_integer(1) == 1 and science.decode_integer(0x8001) == -1
    assert science.decode_integer(maxfinite) == 255 * 2**253
    depth = 254
    membership = np.zeros((2, 32), dtype="u1")
    membership[0, 0] = 1
    membership[1] = np.frombuffer(((1 << 255) - 2).to_bytes(32, "little"), dtype="u1")
    nums = science.basis_numerators(membership, depth)
    assert nums == (1, (1 << 254) - 1)
    for mutation in ("overlap", "missing", "beyond", "out_of_order"):
        bad = membership.copy()
        if mutation == "overlap":
            bad[1, 0] |= 1
        elif mutation == "missing":
            bad[1, 0] &= np.uint8(253)
        elif mutation == "beyond":
            bad[1, 31] |= 128
        else:
            bad = bad[::-1]
        try:
            science.basis_numerators(bad, depth)
        except grade.base.Rejected:
            pass
        else:
            raise AssertionError("invalid bitmap accepted")
    one = np.zeros((1, 2, 2, 2, 2), dtype=np.int8)
    raw = np.zeros((1, *one.shape, 2), dtype="<u2")
    weighted = np.zeros((4, 2, 2, 2, 2), dtype="<u2")
    weighted[0, ..., 0], weighted[1, ..., 0] = maxfinite, 0x8001
    weighted[2, ..., 0], weighted[3, ..., 0] = maxfinite | 32768, 1
    _, m, den, var = science.aligned_margins(
        {"raw_words": raw, "weighted_words": weighted},
        ((0, 2, 254, nums), (2, 4, 254, nums)), one,
    )
    expected = (Fraction(255 * 2**253, 2**133) / 2**254) - Fraction(1, 2**133) * (1 - Fraction(1, 2**254))
    assert Fraction(m[0, 0, 0, 0, 0], den) == expected
    assert Fraction(m[0, 1, 0, 0, 0], den) == -expected
    hand_variance = Fraction(1, 2**254) * (1 - Fraction(1, 2**254)) * Fraction(255*2**253+1, 2**133)**2
    assert Fraction(var[0, 0, 0, 0, 0], den**2) == hand_variance

    families = np.arange(128).reshape(8, 16)
    vectors = np.array([(i*(2**525 + 1) - 2**524, (2**455-i) * (-1 if i % 2 else 1))
                        for i in range(128)], dtype=object)
    result = science.exact_bootstrap(families, vectors, draws=37)
    indices = next(science.resample_indices(families, 37))
    exact = np.array([[sum(int(vectors[int(f), col]) for f in draw) for col in range(2)]
                      for draw in indices], dtype=object)
    assert np.array_equal(result, exact)

    points = {"A(1)": Fraction(1), "W": Fraction(1, 2), "J": Fraction(0)}
    lower = {name: Fraction(1, 4096) for name in science.BOUND}
    lower["1/4-W"] = Fraction(-1, 4)
    lower["-W"] = Fraction(-1, 2)
    gates = {"raw": True, "weighted": True, "joint": False}
    decision = science.threshold_decision(points, lower, True, gates)
    assert decision["W"]["practical_positive"] and decision["J"]["midpoint_equivalent_within_quarter_logit"]
    assert not decision["joint_near_midpoint_interpretation_admitted"]
    lower["W"] = lower["1/4-J"] = Fraction(0)
    result = science.threshold_decision(points, lower, True, gates)
    assert result["W"]["classification"] == result["J"]["classification"] == "unresolved"
    return {"full_bf16_integer_and_depth254_rational_moments": True, "invalid_bitmaps_rejected": 4,
            "wide_exact_bootstrap_draws_checked_against_python": len(indices),
            "strict_zero_and_half_logit_decision_boundaries": True,
            "ineligible_interpretation_does_not_erase_individual_estimates": True}


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        report = {"generated_only": True, "arithmetic": exact_arithmetic(), "custody": mock_scope()}
    print(json.dumps(report, indent=2, sort_keys=True))

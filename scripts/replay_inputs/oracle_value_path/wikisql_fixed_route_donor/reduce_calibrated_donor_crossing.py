"""Explain strict threshold misses after replaying the sealed calibrated effect grade."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import reduce_calibrated_donor_effect as owner


original, fidelity, geometry = owner.metrics, owner.fidelity, owner.geometry
STUDY = "kam-wikisql-development-fixed-route-calibrated-crossing-v1"
OUTPUT = "calibrated-donor-crossing.safe.json"
PUBLISHED_EFFECT_PIN = "e0c79b7f103dc925e50a38bd1c73cb804453a50c840d7900056e7875c7d94d4a"
CROSSING_PROTOCOL_PIN = "fb5348921f2a255ba5eddc3eff0d4e4a127fa3be4b344ec51dbd2035af2bb790"
CORE_SECTIONS = ("counts", "stock", "margin", "switch", "same_answer", "bootstrap", "decision")


MOTION = {
    "both_toward": (0, 0),
    "one_toward_one_flat": (0, 1),
    "one_toward_one_away": (0, 2),
    "both_flat": (1, 1),
    "one_flat_one_away": (1, 2),
    "both_away": (2, 2),
}
RECEIVER_ROLES = np.array([original.FACTUAL, original.CHANGED])
DONOR_ROLES = RECEIVER_ROLES[::-1]


def continuous(values):
    original.require(np.isfinite(values).all(), "crossing summary must remain finite")
    return {
        "mean": float(values.mean()),
        "mean_by_seed": original.fit_means(values),
        "descriptive_p25_median_p75_over_family_fit_pairs": np.quantile(values, [.25, .50, .75]).tolist(),
    }


def arm_geometry(stock, endpoint):
    """Return in-memory indicators, then an export-safe summary for one arm/direction."""
    motion = np.where(endpoint > stock, 0, np.where(endpoint == stock, 1, 2))
    motion.sort(axis=-1)
    crossed = (endpoint > 0).sum(axis=-1)
    worst_margin = endpoint.min(axis=-1)
    categories = {
        name: {
            str(n): int((np.all(motion == signs, axis=-1) & (crossed == n)).sum())
            for n in range(3)
        }
        for name, signs in MOTION.items()
    }
    original.require(sum(sum(row.values()) for row in categories.values()) == stock.shape[0] * stock.shape[1],
                     "movement and crossing table failed to partition the full denominator")
    both_toward = np.all(motion == (0, 0), axis=-1)
    both_toward_below = both_toward & (endpoint < 0).all(axis=-1)
    both_toward_no_cross_with_tie = both_toward & (crossed == 0) & (endpoint == 0).any(axis=-1)
    original.require(int(both_toward_below.sum() + both_toward_no_cross_with_tie.sum()) == categories["both_toward"]["0"],
                     "both-toward subthreshold/tie classification does not reconcile")
    strict = crossed == 2
    original.require(np.array_equal(strict, worst_margin > 0), "strict switches changed")
    deficit = np.maximum(0, -worst_margin)
    shift = (endpoint - stock).mean(axis=-1)
    return {
        "movement_by_count_of_strictly_crossed_mirrors": categories,
        "both_toward_and_both_below_target": original.rate_for_fits(both_toward_below),
        "both_toward_zero_crossings_with_tie": original.rate_for_fits(both_toward_no_cross_with_tie),
        "worst_mirror_exactly_tied": original.rate_for_fits(worst_margin == 0),
        "strict_switch": original.rate_for_fits(strict),
        "average_donor_oriented_shift_logits": continuous(shift),
        "worst_mirror_donor_margin_logits": continuous(worst_margin),
        "nonnegative_output_logit_deficit": continuous(deficit),
    }, both_toward_below, deficit, shift


def summarize(true, sham, role, signs, eligible, archived_stock, *, authenticated_grade):
    """No files, loading, model calls, new switches or advance decision."""
    original.require(authenticated_grade["fidelity"]["passed"] is True
                     and authenticated_grade["fidelity"]["all_prespecified_dose_counts_exact_by_seed"] is True
                     and authenticated_grade["answer_orientation_opened_after_exact_three_fit_dose_replay"] is True
                     and authenticated_grade["held_input_opened"] is False
                     and authenticated_grade["decision"]["evaluated"] is True,
                     "the exact owner grader must authenticate all three development tapes first")
    role, signs, eligible, stock, ordered = original.validate_stock(role, signs, eligible, archived_stock)
    true, sham = (original.admit_treatment(tape, role, eligible, stock) for tape in (true, sham))
    donor_sign = signs[:, None, None, :] * np.array([1, -1])[None, None, :, None]
    stock_to_donor = ordered[:, :, RECEIVER_ROLES, :] * donor_sign
    competent = eligible & (stock_to_donor < 0).all(axis=(1, 2, 3))
    original.require(int(eligible.sum()) == original.FAMILIES and int(competent.sum()) == 31
                     and authenticated_grade["counts"]["stock_competent_eligible_families"] == 31,
                     "the eligible or all-fit stock-competent development scope changed")
    stock_to_donor = stock_to_donor[competent]
    true, sham = (a[:, :, RECEIVER_ROLES, DONOR_ROLES, :][competent] * donor_sign[competent] for a in (true, sham))
    report = {}
    for index, name in enumerate(original.DIRECTIONS):
        base = stock_to_donor[:, :, index, :]
        t_summary, t_below, t_deficit, t_shift = arm_geometry(base, true[:, :, index, :])
        s_summary, s_below, s_deficit, s_shift = arm_geometry(base, sham[:, :, index, :])
        for arm, summary in (("true", t_summary), ("sham", s_summary)):
            original.require(summary["strict_switch"] == authenticated_grade["switch"][name][arm],
                             "strict direction failed to replay the grade")
        report[name] = {
            "stock_average_mirror_crossing_margin_logits": continuous((-base).mean(axis=-1)),
            "stock_both_mirror_crossing_margin_logits": continuous((-base).max(axis=-1)),
            "true": t_summary,
            "sham": s_summary,
            "paired_true_minus_sham_nonnegative_output_logit_deficit": continuous(t_deficit - s_deficit),
            "paired_true_minus_sham_average_donor_oriented_shift": continuous(t_shift - s_shift),
            "paired_both_toward_and_both_below_target": {
                "true_only": original.rate_for_fits(t_below & ~s_below),
                "sham_only": original.rate_for_fits(s_below & ~t_below),
                "both": original.rate_for_fits(t_below & s_below),
                "neither": original.rate_for_fits(~t_below & ~s_below),
            },
        }
    return {"families": int(competent.sum()), "fixed_seeds": list(original.SEEDS), "directions": report}



def require_exact_fields(actual, published, fields):
    for name in fields:
        left = json.dumps(actual[name], sort_keys=True, allow_nan=False, separators=(",", ":"))
        right = json.dumps(published[name], sort_keys=True, allow_nan=False, separators=(",", ":"))
        original.require(left == right, f"the calibrated effect did not exactly replay {name}")


def reduce(args):
    fidelity.read_pinned(args.crossing_protocol, CROSSING_PROTOCOL_PIN)
    published = fidelity.strict_json(fidelity.read_pinned(args.published_effect_receipt, PUBLISHED_EFFECT_PIN))
    original.require(published["study"] == owner.STUDY
                     and published["decision"]["status"] == "misses_registered_threshold"
                     and published["decision"]["evaluated"] is True and published["decision"]["advances"] is False
                     and published["held_input_opened"] is False and published["fidelity"]["passed"] is True,
                     "the pinned published result does not admit this development diagnostic")

    def score(true, sham, role, signs, eligible, stock, *, technical_fidelity_pass):
        scored = original.score(true, sham, role, signs, eligible, stock, technical_fidelity_pass=technical_fidelity_pass)
        require_exact_fields(scored, published, CORE_SECTIONS)
        diagnostic = summarize(true, sham, role, signs, eligible, stock, authenticated_grade=published)
        return scored | {"crossing_diagnostic": diagnostic}

    replayed = owner.reduce(args, score=score)
    diagnostic = replayed.pop("crossing_diagnostic")
    original.require(replayed.keys() == published.keys(), "the published calibrated effect schema did not exactly replay")
    require_exact_fields(replayed, published, sorted(published.keys() - {"owner_grader_sha256"}))
    return {
        "study": STUDY,
        "scope": "stock-competent original development families only",
        "cohort_definition": "stock correct in both worlds and both orders in every fixed fit",
        "diagnostic_only": True,
        "held_input_opened": False,
        "threshold": "strictly positive donor-oriented margin in both answer orders",
        "deficit_definition": "maximum of zero and the negated worst-mirror donor-oriented margin, in output logits",
        "original_effect_replayed_exactly_except_owner_grader_sha256": True,
        "published_effect_receipt_sha256": PUBLISHED_EFFECT_PIN,
        "crossing_protocol_sha256": CROSSING_PROTOCOL_PIN,
        "original_effect_owner_grader_sha256": published["owner_grader_sha256"],
        "replay_effect_owner_grader_sha256": replayed["owner_grader_sha256"],
        "diagnostic_grader_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "metric_implementation_sha256": published["metric_implementation_sha256"],
        "tape_manifest_sha256": published["tape_manifest_sha256"],
        "tape_sha256_by_seed": published["tape_sha256_by_seed"],
        "jobs_by_seed": published["jobs_by_seed"],
        "canary_job_id": published["canary"]["job_id"],
        **diagnostic,
    }


def write(args):
    geometry.owner_path(args.out.parent, directory=True)
    output_dir = args.out.parent.resolve()
    inputs = (args.stage, args.geometry_stage, args.overlay_stage, args.layout_stage, args.archived_band_stage)
    original.require(args.out.name == OUTPUT and not args.out.exists() and not args.out.is_symlink()
                     and all(not output_dir.is_relative_to(path.resolve()) for path in inputs),
                     "the crossing diagnostic needs a fresh output outside every archived source directory")
    result = reduce(args)
    with TemporaryDirectory(prefix=".pending-calibrated-donor-crossing-", dir=args.out.parent) as temporary:
        draft = Path(temporary) / args.out.name
        geometry.write(draft, result)
        os.link(draft, args.out)


def main():
    os.umask(0o077)
    parser = owner.argument_parser(__doc__)
    parser.add_argument("--crossing-protocol", type=Path, required=True)
    parser.add_argument("--published-effect-receipt", type=Path, required=True)
    write(parser.parse_args())


if __name__ == "__main__":
    main()

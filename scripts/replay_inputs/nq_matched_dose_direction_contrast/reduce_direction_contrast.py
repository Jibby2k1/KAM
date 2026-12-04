"""Retrospective paired X-minus-U analysis of the completed NQ engineering role."""

import reduce_behavior as original


STUDY = "kam-nq-matched-dose-direction-contrast-development-followup-v1"
PREDECESSOR_AGGREGATE_SHA256 = "05561f7860c20c479deb148d870f0aaa96853e3194462975ffa7f5d5ff5afa8b"
PRIMARY_STATE = (original.SILU, 256)
PRIMARY_DOSE = "high"


def analyze(records, roster, *, predecessor_aggregate_sha256):
    """Summarize authenticated records after the caller replays the prior grade.

    The caller must compare the original reduction and authority bindings
    against the exact predecessor aggregate before invoking this follow-up.
    The two directions use the same frozen target; original physical
    admission verifies the realized magnitudes to their registered caliper.
    """
    original.require(predecessor_aggregate_sha256 == PREDECESSOR_AGGREGATE_SHA256,
                     "predecessor aggregate differs from the completed engineering grade")
    stock, matched = original.load_arrays(records, roster)
    deltas = matched - stock[:, :, :, None, :, None, None]
    removed = original.HOSTS.index("removed")
    sham = original.HOSTS.index("sham")
    x = original.DIRECTIONS.index("x")
    u = original.DIRECTIONS.index("u")
    signed_transport = .5 * (deltas[:, :, :, :, removed] - deltas[:, :, :, :, sham])
    direction = signed_transport[:, :, :, :, x] - signed_transport[:, :, :, :, u]
    draws = original.paired_draws()

    indices = {state: i for i, state in enumerate(original.STATES)}
    primary_index = indices[PRIMARY_STATE], original.DOSES.index(PRIMARY_DOSE)
    primary = original.readout(direction[:, :, primary_index[0], :, primary_index[1]], draws)
    other = {}
    for (arm, age), state_index in indices.items():
        for dose_index, dose in enumerate(original.DOSES):
            if (state_index, dose_index) != primary_index:
                other[f"{arm}:{age}:{dose}"] = original.readout(direction[:, :, state_index, :, dose_index], draws)
    interaction = {
        age: direction[:, :, indices[(original.SILU, age)]] - direction[:, :, indices[(original.LINEAR, age)]]
        for age in (64, 256)
    }
    by_architecture = {
        f"{age}:{dose}": original.readout(values[:, :, :, i], draws)
        for age, values in interaction.items() for i, dose in enumerate(original.DOSES)
    }
    change_in_interaction = {
        dose: original.readout((interaction[256] - interaction[64])[:, :, :, i], draws)
        for i, dose in enumerate(original.DOSES)
    }
    return {
        "study": STUDY, "scope": "retrospective_descriptive_engineering_followup_after_aggregate_seen",
        "predecessor_aggregate_sha256": PREDECESSOR_AGGREGATE_SHA256,
        "predecessor_protocol_sha256": original.PROTOCOL_SHA256,
        "physical_aggregate_sha256": original.PHYSICAL_AGGREGATE_SHA256,
        "articles": len(roster), "articles_by_width": dict.fromkeys(original.BANDS, original.PER_BAND),
        "fit_seeds": list(original.SEEDS), "units": "teacher_forced_nats_per_answer_token",
        "direction_contrast": "X_minus_U",
        "primary_cell": {"arm": PRIMARY_STATE[0], "age": PRIMARY_STATE[1], "dose": PRIMARY_DOSE,
                         "bank_contrast": "witness_minus_editorial"},
        "primary": primary, "other_cells": other,
        "direction_by_architecture_contrast": "SiLU_X_minus_U_minus_linear_X_minus_U",
        "direction_by_architecture": by_architecture,
        "change_in_direction_by_architecture_256_minus_64": change_in_interaction,
        "bootstrap": {"scope": "descriptive_pointwise", "method": "paired_width_stratified_article_percentile",
                      "draws": original.DRAWS, "seed": original.BOOTSTRAP_SEED,
                      "width_weights": dict.fromkeys(original.BANDS, .5)},
    }

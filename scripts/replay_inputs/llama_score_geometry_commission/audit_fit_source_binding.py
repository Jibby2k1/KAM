"""Verify frozen fit source bindings and summarize the realized score grid locally."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np

from fit_loss_grid import GRID, ROLES, design_rows, fingerprint, fit, selected_mask, selection_load


def score_profile(rms):
    """Summarize candidate doses, including available but unissued held cells."""
    levels = rms[:, GRID > 0]
    steps = np.diff(levels, axis=1)
    if np.any(steps < -1e-12):
        raise ValueError("the positive score grid is not monotone")
    return {
        "nominal_positive_rms": GRID[GRID > 0].tolist(),
        "minimum_question_mean": levels.min(axis=0).tolist(),
        "mean_question_mean": levels.mean(axis=0).tolist(),
        "maximum_question_mean": levels.max(axis=0).tolist(),
        "questions_with_equal_adjacent_levels": (np.abs(steps) <= 1e-12).sum(axis=0).tolist(),
    }


def audit(qualification_path, sources, tapes, seal_path):
    qualification = json.loads(qualification_path.read_text())
    if qualification["qualified"] is not True or qualification["cross_role_support_vs_any"] is not True:
        raise ValueError("the fit source did not pass cohort qualification")
    commitments = {
        "fit": (qualification["fit_qualified"], qualification["fit_private_sha256"]),
        **{role: (qualification["retained_roles"][role]["n"],
                  qualification["retained_roles"][role]["private_sha256"]) for role in ROLES[1:]},
    }
    seal_pin = fingerprint(seal_path)
    seal = selection_load(seal_path, seal_pin)
    tape_pins = [fingerprint(path) for path in tapes]
    if seal["fit_and_development_pins"] != tape_pins[:2] or seal["held_source_pin"] != commitments["held"][1]:
        raise ValueError("the fit or development tapes do not match the seal")
    table = design_rows(tapes, tape_pins, ROLES)

    summary = {}
    for role, source, (meta, mask, fields) in zip(ROLES, sources, table, strict=True):
        count, pin = commitments[role]
        if fingerprint(source) != pin or meta["source_pin"] != pin:
            raise ValueError(f"{role} source binding mismatch")
        ids = [row["id"] for row in json.loads(source.read_text())["rows"]]
        if len(ids) != count or fields["source_ids"].tolist() != ids:
            raise ValueError(f"{role} ordered source binding mismatch")
        if meta["config"] != seal["config"]:
            raise ValueError(f"{role} runtime differs from the seal")
        if role == "held" and (meta["selection_pin"] != seal_pin or not np.array_equal(mask, selected_mask(seal))):
            raise ValueError("held cells differ from the sealed selections")
        summary[role] = {"n": count, "source_sha256": pin, "measured_cells": int(mask.sum()),
                         "candidate_score_profile": score_profile(fields["score_rms"])}
    choices = fit(table[0][2]["loss"], table[1][2]["loss"])
    if (seal["choices"] != [chosen.tolist() for chosen, _ in choices]
            or seal["development_nll"] != [nll.tolist() for _, nll in choices]):
        raise ValueError("the fit and development tapes do not replay the selection")
    return {
        "study": "kam-llama-fit-cohort-binding-v1",
        "qualification_sha256": fingerprint(qualification_path),
        "selection_sha256": seal_pin,
        "tape_sha256": dict(zip(ROLES, tape_pins, strict=True)),
        "ordered_source_ids_and_disjointness_verified": True,
        "candidate_grid_includes_unissued_held_levels": True,
        "selection_replayed": True,
        "roles": summary,
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", required=True, type=Path)
    parser.add_argument("--source", required=True, nargs=3, type=Path, metavar=("FIT", "DEVELOPMENT", "HELD"))
    parser.add_argument("--tape", required=True, nargs=3, type=Path, metavar=("FIT", "DEVELOPMENT", "HELD"))
    parser.add_argument("--seal", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.parent.stat().st_mode & 0o077:
        raise ValueError("write the aggregate receipt in an owner-only directory")
    result = audit(args.qualification, args.source, args.tape, args.seal)
    with args.out.open("x") as output:
        json.dump(result, output, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()

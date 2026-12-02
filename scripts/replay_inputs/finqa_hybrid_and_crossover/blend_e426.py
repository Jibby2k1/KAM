"""Fit or blind-rank the deterministic E426 lexical–dense baseline."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import math

import numpy as np

from e424_features import NATIVE
from e424_io import Stop, encode, fresh_owner, need, pin, read_bytes, stable_json, stage_lock, write_new
from e426_data import add_role_flags, read_role
from e426_model import LAMBDAS, MAX_STEPS, METRICS, TOLERANCE, design, fit, linear_score, order_choice, stable_ranking


STUDY = "kam-finqa-supervised-blend-e426-v1"
PROTOCOL = "5040acfbbd634783bf6aaf15325076e6528e65620741e2137eba6cc01af5cdcd"
HERE = Path(__file__).resolve().parent
MANIFEST = "E426_STAGE.sha256"
NAMES = {"E426_METHODS.md", "e424_io.py", "e424_features.py", "export_finqa_role_labels.py",
         "e424_owner_source.py", "e426_model.py", "e426_data.py", "blend_e426.py", "audit_e426.py",
         "fixture_e426.py", "GENERATED_E426.safe.json", "HANDOFF_E426.md"}
BLIND_PINS = {"token_receipt_sha256", "encoding_receipt_sha256", "tokens_sha256", "features_sha256",
              "blind_input_sha256", "source_safe_sha256", "lexical_receipt_sha256", "lexical_rank_sha256",
              "lexical_implementation_sha256"}
OWNER_PIN = "owner_label_receipt_sha256"
FIT_OUT_FIELDS = {"study", "protocol_sha256", "stage_sha256", "fit", "tuning", "selected", "tuning_grid",
                  "native_dev_opened"}
RANK_OUT_FIELDS = {"study", "protocol_sha256", "stage_sha256", "selection_sha256", "dev",
                   "rows", "candidates", "ranking_sha256", "native_gold_opened"}
GRID_FIELDS = METRICS | {"lambda", "coefficients", "penalized_fit_loss", "projected_gradient_inf",
                         "selected_face_steps"}


def verify_stage(expected):
    members = stage_lock(HERE, MANIFEST, expected, NAMES)
    need(members["E426_METHODS.md"] == PROTOCOL, "e426-protocol-stage-bind")


def read_selection(path, expected, stage_pin, fit_scope, tune_scope):
    value = stable_json(read_bytes(path, expected, 64 * 1024, private=False))
    need(set(value) == FIT_OUT_FIELDS and value["study"] == STUDY and value["protocol_sha256"] == PROTOCOL
         and value["stage_sha256"] == stage_pin and value["native_dev_opened"] is False,
         "e426-fitting-seal-scope")
    for scope in (fit_scope, tune_scope):
        bound = value[scope.role]
        need(set(bound) == BLIND_PINS | {OWNER_PIN} and all(pin(x) for x in bound.values())
             and bound["source_safe_sha256"] == scope.source and bound["blind_input_sha256"] == scope.wire,
             "e426-fitting-seal-role")
    need(value["fit"]["lexical_implementation_sha256"] == value["tuning"]["lexical_implementation_sha256"],
         "e426-fit-tuning-lexical-implementation")
    grid = value["tuning_grid"]
    need(type(grid) is list and len(grid) == len(LAMBDAS), "e426-fit-grid-size")
    for penalty, row in zip(LAMBDAS, grid, strict=True):
        need(set(row) == GRID_FIELDS and row["lambda"] == penalty
             and type(row["coefficients"]) is list and len(row["coefficients"]) == 3
             and all(type(x) in (int, float) and math.isfinite(x) for x in row["coefficients"])
             and all(type(row[key]) in (int, float) and math.isfinite(row[key])
                     for key in METRICS | {"penalized_fit_loss", "projected_gradient_inf"})
             and min(row["coefficients"][:2]) >= 0.
             and 0. <= row["complete_at_3"] <= row["recall_at_3"] <= 1.
             and row["positive_nll"] >= -1e-12 and row["penalized_fit_loss"] >= -1e-12
             and 0. <= row["projected_gradient_inf"] <= 2 * TOLERANCE
             and type(row["selected_face_steps"]) is int and 0 <= row["selected_face_steps"] <= MAX_STEPS,
             "e426-fit-grid-certificate")
    need(value["selected"] == min(grid, key=order_choice), "e426-fit-grid-selection")
    return value


def seal_fit(output, stage_pin, fit_role, tune_role):
    fit_panel, fit_lex, fit_pins = fit_role
    tune_panel, tune_lex, tune_pins = tune_role
    need(fit_panel.scope.role == "fit" and tune_panel.scope.role == "tuning", "e426-sealed-fit-input-roles")
    need(fit_pins["lexical_implementation_sha256"] == tune_pins["lexical_implementation_sha256"],
         "e426-fit-tuning-lexical-implementation")
    grid, selected = fit(fit_panel, fit_lex, tune_panel, tune_lex)
    fit_seal = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
                "fit": {**fit_panel.pins, **fit_pins}, "tuning": {**tune_panel.pins, **tune_pins},
                "selected": selected, "tuning_grid": grid, "native_dev_opened": False}
    fresh_owner(output)
    return write_new(output / "selection.safe.json", encode(fit_seal))


def seal_rank(output, stage_pin, selection_pin, selection, dev_role):
    panel, lexical, lexical_pins = dev_role
    need(panel.scope.role == "official-development" and panel.groups is None and panel.supports is None
         and panel.pins[OWNER_PIN] is None, "e426-nonblind-scoring-role")
    scores = linear_score(design(panel, lexical), np.asarray(selection["selected"]["coefficients"], dtype=np.float64))
    need(np.isfinite(scores).all(), "e426-blind-nonfinite-logits")
    ranks = stable_ranking(scores, panel.offsets)
    archive = BytesIO()
    np.savez(archive, scores=scores[None, :], ranked_ordinals=ranks[None, :], candidate_indptr=panel.offsets)
    fresh_owner(output)
    ranking_pin = write_new(output / "ranking.private.npz", archive.getvalue())
    parents = {**panel.pins, **lexical_pins}
    del parents[OWNER_PIN]
    receipt = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
               "selection_sha256": selection_pin, "dev": parents, "rows": panel.scope.questions,
               "candidates": len(scores), "ranking_sha256": ranking_pin, "native_gold_opened": False}
    return write_new(output / "rank.safe.json", encode(receipt))


def fit_entry(args):
    verify_stage(args.stage_sha256)
    fit_role = read_role(args, "fit", NATIVE["fit"])
    tuning_role = read_role(args, "tuning", NATIVE["tuning"])
    print(seal_fit(args.output, args.stage_sha256, fit_role, tuning_role))


def rank_entry(args):
    verify_stage(args.stage_sha256)
    choice = read_selection(args.selection, args.selection_sha256, args.stage_sha256,
                            NATIVE["fit"], NATIVE["tuning"])
    blind = read_role(args, "dev", NATIVE["official-development"])
    print(seal_rank(args.output, args.stage_sha256, args.selection_sha256, choice, blind))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fitting = commands.add_parser("fit")
    for role in ("fit", "tuning"):
        add_role_flags(fitting, role, label=True)
    fitting.set_defaults(go=fit_entry)
    blind = commands.add_parser("rank")
    add_role_flags(blind, "dev", label=False)
    blind.add_argument("--selection", type=Path, required=True)
    blind.add_argument("--selection-sha256", required=True)
    blind.set_defaults(go=rank_entry)
    for command in (fitting, blind):
        command.add_argument("--stage-sha256", required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        args.go(args)
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, TypeError, KeyError, ValueError, np.linalg.LinAlgError):
        raise SystemExit("e426-input-or-custody") from None


if __name__ == "__main__":
    main()

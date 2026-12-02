"""Checkpoint sealing and blind ranking custody for E424."""

from io import BytesIO
from pathlib import Path
import math
import stat

import numpy as np
import torch

from e424_io import digest, encode, fresh_owner, need, pin, read_bytes, stage_lock, stable_json, write_new
from e424_model import (CONTROL, FITTED, FROZEN, TRUE, Panel, Ranker, arm_roster, fit_models,
                        metrics, model_arrays, score_panel, select, stable_ranks, torch_policy)

STUDY = "kam-finqa-evidence-rank-e424-v1"
MANIFEST = "E424_STAGE.sha256"
PROTOCOL = "5c657dce17cd97b8c4def52893b29dafd3e7fb771424d4532a59599bbe349fdf"
HERE = Path(__file__).resolve().parent
ROSTER = {"PROSPECTIVE_E424.md", "e424_io.py", "e424_features.py", "e424_model.py",
          "export_finqa_role_labels.py", "e424_stage.py", "fit_finqa_e424.py", "rank_finqa_e424.py",
          "preflight_finqa_e424.py", "fixture_e424.py", "generated-fit-rank.safe.json", "HANDOFF_E424.md"}
SELECTION_FIELDS = {"study", "protocol_sha256", "stage_sha256", "fit", "tuning", "device_type",
                    "native_dev_opened", "checkpoints", "tuning_frozen_cosine", "tuning_grid",
                    "choices", "null_support_audit", "matched_exposure"}
PIN_FIELDS = {"token_receipt_sha256", "encoding_receipt_sha256", "tokens_sha256", "features_sha256",
              "blind_input_sha256", "source_safe_sha256", "owner_label_receipt_sha256"}
METRIC_FIELDS = {"complete_at_3", "recall_at_3", "positive_nll"}


def verify_stage(wanted):
    members = stage_lock(HERE, MANIFEST, wanted, ROSTER)
    need(members["PROSPECTIVE_E424.md"] == PROTOCOL, "e424-protocol-stage-bind")


def zip_arrays(arrays):
    stream = BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def checkpoint_name(arm, seed):
    return f"{arm}-{seed}.npz"


def save_selection(path, fit, tuning, config, device, stage_pin):
    values, chosen = fit_models(fit, tuning, config, device)
    fresh_owner(path)
    models = path / "checkpoints"
    models.mkdir(mode=0o700)
    checkpoints = []
    for (arm, seed), arrays in chosen.items():
        name = checkpoint_name(arm, seed)
        state_hash = write_new(models / name, zip_arrays(arrays))
        checkpoints.append({"arm": arm, "seed": seed, "filename": name, "state_sha256": state_hash})
    seal = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
            "fit": fit.pins, "tuning": tuning.pins, "device_type": device,
            "native_dev_opened": False, "checkpoints": checkpoints, **values}
    return write_new(path / "selection.safe.json", encode(seal))


def verify_metrics(value):
    need(type(value) is dict and set(value) == METRIC_FIELDS
         and all(type(v) in (int, float) and math.isfinite(v) for v in value.values())
         and 0 <= value["complete_at_3"] <= value["recall_at_3"] <= 1
         and value["positive_nll"] >= -1e-12, "e424-sealed-metric")
    return value


def verify_selection(path, want, cfg, stage_pin, fit_scope, tuning_scope):
    need(path.is_dir() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o700
         and {p.name for p in path.iterdir()} == {"selection.safe.json", "checkpoints"},
         "e424-sealed-selection-bundle")
    selection = stable_json(read_bytes(path / "selection.safe.json", want, 512 * 1024))
    need(type(selection) is dict and set(selection) == SELECTION_FIELDS and selection["study"] == STUDY
         and selection["protocol_sha256"] == PROTOCOL and selection["stage_sha256"] == stage_pin
         and selection["native_dev_opened"] is False and selection["device_type"] in ("cpu", "cuda"),
         "e424-selection-scope")
    for scope in (fit_scope, tuning_scope):
        binding = selection[scope.role]
        need(type(binding) is dict and set(binding) == PIN_FIELDS and all(pin(v) for v in binding.values())
             and binding["source_safe_sha256"] == scope.source and binding["blind_input_sha256"] == scope.wire,
             "e424-selection-role-bind")
    verify_metrics(selection["tuning_frozen_cosine"])
    actual_grid = selection["tuning_grid"]
    expected_grid = [(arm, seed, rate, age) for arm in FITTED for seed in cfg.seeds
                     for rate in cfg.rates for age in cfg.ages]
    need(type(actual_grid) is list and len(actual_grid) == len(expected_grid), "e424-selection-grid-size")
    grid = {}
    for record, (arm, seed, rate, age) in zip(actual_grid, expected_grid):
        identity = {"arm": arm, "seed": seed, "rate": rate, "age": age}
        need(type(record) is dict and set(record) == METRIC_FIELDS | set(identity)
             and all(record[k] == v for k, v in identity.items()), "e424-selection-grid-coordinate")
        grid[arm, seed, rate, age] = verify_metrics({k: record[k] for k in METRIC_FIELDS})
    choices = select(grid, cfg)
    need(selection["choices"] == choices and choices[CONTROL] == choices[TRUE], "e424-sealed-grid-choice")
    for field in ("null_support_audit", "matched_exposure"):
        records = selection[field]
        need(type(records) is list and len(records) == len(cfg.seeds)
             and [row["seed"] for row in records] == list(cfg.seeds), "e424-selection-seed-audit")
    for rec in selection["matched_exposure"]:
        n = fit_scope.questions
        per_epoch = (n + cfg.batch - 1) // cfg.batch
        full, remaining = divmod(cfg.ages[-1], per_epoch)
        need(set(rec) == {"seed", "updates", "queries_exposed", "update_tape_sha256"}
             and rec["updates"] == cfg.ages[-1] and rec["queries_exposed"] == full * n + remaining * cfg.batch
             and pin(rec["update_tape_sha256"]), "e424-selection-exposure")
    for rec in selection["null_support_audit"]:
        need(set(rec) == {"seed", "rows", "supports", "overlap", "whole_set_matches", "forced_rows",
                         "support_by_type", "overlap_by_type", "expected_overlap_by_type", "assignment_sha256"}
             and pin(rec["assignment_sha256"]) and rec["rows"] == fit_scope.questions
             and 0 <= rec["forced_rows"] <= rec["whole_set_matches"] <= rec["rows"]
             and rec["supports"] >= rec["rows"] and 0 <= rec["overlap"] <= rec["supports"]
             and len(rec["support_by_type"]) == len(rec["overlap_by_type"]) == len(rec["expected_overlap_by_type"]) == 2
             and sum(rec["support_by_type"]) == rec["supports"] and sum(rec["overlap_by_type"]) == rec["overlap"]
             and all(0 <= o <= s and 0 <= e <= s for o, s, e in
                     zip(rec["overlap_by_type"], rec["support_by_type"], rec["expected_overlap_by_type"])),
             "e424-selection-null-audit")
    model_dir = path / "checkpoints"
    arms = arm_roster(cfg)[1:]
    need(model_dir.is_dir() and not model_dir.is_symlink()
         and stat.S_IMODE(model_dir.stat().st_mode) == 0o700
         and {p.name for p in model_dir.iterdir()} == {checkpoint_name(*pair) for pair in arms},
         "e424-selection-checkpoint-bundle")
    records = selection["checkpoints"]
    need(type(records) is list and len(records) == len(arms), "e424-sealed-checkpoint-count")
    checkpoints = {}
    for record, (arm, seed) in zip(records, arms):
        name = checkpoint_name(arm, seed)
        need(type(record) is dict and set(record) == {"arm", "seed", "filename", "state_sha256"}
             and record["arm"] == arm and record["seed"] == seed and record["filename"] == name,
             "e424-sealed-checkpoint-coordinate")
        raw = read_bytes(model_dir / name, record["state_sha256"], 2 * 1024**2)
        expected = model_arrays(arm, seed, cfg)
        with np.load(BytesIO(raw), allow_pickle=False) as arrays:
            need(len(arrays.files) == len(expected) and set(arrays.files) == set(expected),
                 "e424-sealed-checkpoint-array-roster")
            state = {key: arrays[key] for key in expected}
        need(all(arr.shape == expected[key].shape and arr.dtype == np.dtype(np.float32)
                 and np.isfinite(arr).all() for key, arr in state.items()), "e424-sealed-checkpoint-array")
        checkpoints[arm, seed] = state
    return selection, checkpoints


def save_rank(path, selection_pin, dev, checkpoints, cfg, device, stage_pin):
    need(dev.supports is None and dev.groups is None and dev.pins["owner_label_receipt_sha256"] is None,
         "e424-nonblind-input")
    torch_policy()
    panel = Panel(dev, device)
    arms = arm_roster(cfg)
    need(set(checkpoints) == set(arms[1:]), "e424-blind-rank-checkpoint-roster")
    logits, ranks = [], []
    for arm, seed in arms:
        model = Ranker(arm, seed, cfg, device, arrays=checkpoints.get((arm, seed)))
        scores = score_panel(model, panel, cfg.batch)
        logits.append(scores)
        ranks.append(stable_ranks(scores, dev.offsets))
    ranking = zip_arrays({"scores": np.stack(logits), "ranked_ordinals": np.stack(ranks),
                          "candidate_indptr": dev.offsets})
    fresh_owner(path)
    ranking_pin = write_new(path / "ranking.private.npz", ranking)
    provenance = dict(dev.pins)
    del provenance["owner_label_receipt_sha256"]
    receipt = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
               "selection_sha256": selection_pin, **provenance,
               "rows": dev.scope.questions, "candidates": int(dev.offsets[-1]),
               "arms": [{"arm": arm, "seed": seed} for arm, seed in arms],
               "ranking_sha256": ranking_pin, "native_gold_opened": False}
    return write_new(path / "rank.safe.json", encode(receipt))


def cli_device(device):
    need(device == "cpu" or torch.cuda.is_available(), "e424-requested-cuda-unavailable")

"""Replay frozen development source cuts in the already nominated Flash band."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import band_flash as development
import held_flash as held
import stock_mass as stock


STUDY = "kam-wikisql-development-band-source-specificity-worker-v1"
MASS_STUDY = "kam-wikisql-development-band-mass-match-v1"
ROSTER_STUDY = "kam-wikisql-development-band-mass-match-roster-v1"
MASS_SAFE = "mass-match.safe.json"
MASS_PRIVATE = "mass-match-roster.private.json"
EXISTING_CUT = "9-16.cut_band"
STOCK = "native_stock"
COMBINED = "band_combined_cut"
ANCHOR = "band_anchor_cut"
NONANCHOR = "band_nonanchor_cut"
DISTANCE = "band_distance_background_cut"
MASS = "band_mass_background_cut"
NOVEL_ARMS = (ANCHOR, NONANCHOR, DISTANCE, MASS)
ARMS = (STOCK, COMBINED, *NOVEL_ARMS)
NOMINEE, LAYERS, SEEDS = stock.NOMINEE, stock.LAYERS, stock.SEEDS
MASS_FAILURES = ("zero_evidence_mass", "mass_error_above_20_percent")
MASS_ROW_FIELDS = {"id", "distance_status", "nearest_distance_rank", "mass_match_status",
                   "best_mass_distance_rank", "selected_mass_distance_rank"}


def planned_senders(case, decision):
    (anchor, evidence, candidates), _ = stock.sender_groups(case)
    state = case["match_status"]
    expected_near = 0 if candidates else None
    near = decision["nearest_distance_rank"]
    if (set(decision) != MASS_ROW_FIELDS or decision["id"] != case["id"] or decision["distance_status"] != state
            or near != expected_near or type(near) is not type(expected_near)):
        raise ValueError("mass release changed the case, feasibility or nearest distance rank")
    best, selected, mass_state = (decision[name] for name in ("best_mass_distance_rank", "selected_mass_distance_rank", "mass_match_status"))
    if not candidates:
        if mass_state != state or best is not None or selected is not None:
            raise ValueError("the mass release assigned a cut to a distance-infeasible family")
    elif (type(best) is not int or not 0 <= best < len(candidates)
          or mass_state not in ("matched", *MASS_FAILURES)
          or (mass_state == "matched" and (type(selected) is not int or selected != best))
          or (mass_state != "matched" and selected is not None)):
        raise ValueError("the selected mass candidate violates the frozen distance-ranked roster")

    return {STOCK: (), COMBINED: tuple(sorted(anchor + evidence)), ANCHOR: anchor, NONANCHOR: evidence or None,
            DISTANCE: candidates[near] if near is not None else None,
            MASS: candidates[selected] if selected is not None else None}


def new_record(case, decision, groups):
    worlds = [{"margins": dict.fromkeys(ARMS), "audit": dict.fromkeys(ARMS)} for _ in range(held.WORLDS)]
    return {"id": case["id"], "width": case["width"], "receivers": case["width"] - case["receiver"],
            "distance_status": decision["distance_status"], "mass_match_status": decision["mass_match_status"],
            "nearest_distance_rank": decision["nearest_distance_rank"],
            "selected_mass_distance_rank": decision["selected_mass_distance_rank"],
            "sender_counts": {arm: len(positions) if positions is not None else None for arm, positions in groups.items()},
            "worlds": worlds}


def read(tokens, mask, case, arm, infer, hook, margins):
    hook.set_run(case, arm)
    terminal = infer(tokens, mask).detach().to("cpu", copy=True)
    audit = development.check_schedule(hook, arm)
    raw = margins(terminal)
    return terminal, raw, development.signed_margin_words(raw), audit


def issue_cut(tokens, mask, case, senders, infer, hook, margins):
    # Swap sender positions only. The historical band hook and action stay fixed.
    _, raw, words, audit = read(tokens, mask, case | {"evidence": senders}, EXISTING_CUT, infer, hook, margins)
    keep = [audit[index] for index in LAYERS]
    if any(item.get("action") != "cut" or item.get("unregistered_receiver_words_exact") is not True for item in keep):
        raise ValueError("a source intervention lost its frozen band cut or receiver-prefix parity")
    return raw, words, keep


def replay(cases, decisions, archived_stock, archived_combined, infer, hook, margins, exact, native_context, device):
    groups = [planned_senders(case, decision) for case, decision in zip(cases, decisions, strict=True)]
    records = [new_record(case, decision, group) for case, decision, group in zip(cases, decisions, groups, strict=True)]
    unhooked_logits, unhooked_stock = held.clean_reference(cases, infer, margins, native_context, device)
    for stock_row, historical in zip(unhooked_stock, archived_stock, strict=True):
        if [development.signed_margin_words(pair) for pair in stock_row["worlds"]] != historical:
            raise ValueError("fresh unhooked stock changed archived Flash margin words")

    with native_context(), hook.installed():
        for case, clean, historical, record in zip(cases, unhooked_logits, archived_stock, records, strict=True):
            for index, (expected, expected_words, world) in enumerate(zip(clean, historical, record["worlds"], strict=True)):
                tokens, mask = held.mirror_batch(case, index, device)
                terminal, raw, words, _ = read(tokens, mask, case, development.STOCK, infer, hook, margins)
                if not exact(terminal, expected) or words != expected_words:
                    raise ValueError("hooked native stock changed independent terminal words or margins")
                same, _, same_words, _ = read(tokens, mask, case, development.SELF, infer, hook, margins)
                if not exact(same, expected) or same_words != expected_words:
                    raise ValueError("same-value verification changed independent terminal words or margins")
                world["margins"][STOCK], world["audit"][STOCK] = raw, []

        for case, historical, record, group in zip(cases, archived_combined, records, groups, strict=True):
            for index, (expected, world) in enumerate(zip(historical, record["worlds"], strict=True)):
                tokens, mask = held.mirror_batch(case, index, device)
                raw, words, audit = issue_cut(tokens, mask, case, group[COMBINED], infer, hook, margins)
                if words != expected:
                    raise ValueError("the original combined band cut failed archived margin-word replay")
                world["margins"][COMBINED], world["audit"][COMBINED] = raw, audit

        for ordinal, (case, record, group) in enumerate(zip(cases, records, groups, strict=True)):
            for index, world in enumerate(record["worlds"]):
                tokens, mask = held.mirror_batch(case, index, device)
                for arm in NOVEL_ARMS:
                    positions = group[arm]
                    if positions is not None:
                        raw, _, audit = issue_cut(tokens, mask, case, positions, infer, hook, margins)
                        world["margins"][arm], world["audit"][arm] = raw, audit
            print(f"Replayed source-specificity case {ordinal + 1}/{len(cases)}", flush=True)
    return records


def admit_mass_release(safe, roster, geometry, geometry_pin, cases):
    shared = {"geometry_manifest_sha256": geometry_pin, "wire_sha256": geometry["wire_sha256"],
              "geometry_roster_sha256": geometry["roster_sha256"], "protocol_sha256": stock.PROTOCOL_SHA256,
              "development_receipt_sha256": stock.DEVELOPMENT_SHA256, "edge_development_receipt_sha256": held.DEVELOPMENT_SHA256,
              "fixed_seeds": list(SEEDS), "layers_one_based": list(range(NOMINEE[0], NOMINEE[1] + 1)),
              "query_heads": stock.HEAD_LAYOUT[0], "families": len(cases)}
    inherited = ("stock_profile_manifest_sha256", "stock_profile_tape_sha256_by_seed", "job_ids_by_seed", "chooser_sha256")
    if (safe["study"] != MASS_STUDY or roster["study"] != ROSTER_STUDY
            or any(safe[name] != value or roster[name] != value for name, value in shared.items())
            or any(roster[name] != safe[name] for name in inherited)
            or any(safe[name] is not False for name in ("answer_orientation_opened", "edited_outcomes_read", "held_input_used"))
            or safe["scope"] != "development unedited stock only"
            or roster["rank_convention"] != "zero-based original distance order"
            or not all(held.is_digest(safe[name]) for name in ("stock_profile_manifest_sha256", "chooser_sha256", "private_roster_sha256"))):
        raise ValueError("the mass-match release did not preserve stock-only source and fit authority")
    fit_keys = set(map(str, SEEDS))
    profile_pins, jobs = (safe[name] for name in ("stock_profile_tape_sha256_by_seed", "job_ids_by_seed"))
    if (set(profile_pins) != fit_keys or set(jobs) != fit_keys
            or not all(map(held.is_digest, profile_pins.values())) or len(set(profile_pins.values())) != len(SEEDS)
            or len(set(jobs.values())) != len(SEEDS)
            or any(not isinstance(job, str) or not job.isascii() or not job.isdecimal() or int(job) <= 0 for job in jobs.values())):
        raise ValueError("mass matches must come from three distinct sealed stock-only fits")
    rows = roster["rows"]
    mass_count = distance_count = 0
    for case, row in zip(cases, rows, strict=True):
        groups = planned_senders(case, row)
        mass_count += groups[MASS] is not None
        distance_count += groups[DISTANCE] is not None
    if (safe["mass_matched_families"] != mass_count or safe["mass_unmatched_families"] != len(cases) - mass_count
            or safe["geometry_matched_families"] != distance_count or geometry["matched_families"] != distance_count
            or safe["mass_match_status_counts"] != dict(Counter(row["mass_match_status"] for row in rows))):
        raise ValueError("mass-match release changed the optional comparator denominator")
    return rows


def admit(args):
    from source_geometry import MANIFEST, owner_path, read_pinned

    cases, archived_stock, pins = stock.admit(args)
    owner_path(args.mass_match_dir, directory=True)
    safe = read_pinned(args.mass_match_dir / MASS_SAFE, args.mass_match_receipt_sha256)
    roster = read_pinned(args.mass_match_dir / MASS_PRIVATE, safe["private_roster_sha256"], private=True)
    geometry = read_pinned(args.geometry_stage / MANIFEST, args.geometry_manifest_sha256)
    decisions = admit_mass_release(safe, roster, geometry, args.geometry_manifest_sha256, cases)

    # Read only the already-authenticated historical combined arm from the old tape.
    archived_tape = read_pinned(args.archived_band_tape, pins["archived_worker_tape_sha256"], private=True)
    archived_combined = [[development.signed_margin_words(world["margins"][EXISTING_CUT]) for world in row["worlds"]]
                         for row in archived_tape["records"]]
    pins.update({"mass_match_receipt_sha256": args.mass_match_receipt_sha256,
                 "mass_match_roster_sha256": safe["private_roster_sha256"],
                 "stock_profile_manifest_sha256": safe["stock_profile_manifest_sha256"]})
    return cases, decisions, archived_stock, archived_combined, pins


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, raw_margins
    from residual_patch import write_json

    os.umask(0o077)
    cases, decisions, archived_stock, archived_combined, pins = admit(args)
    index = SEEDS.index(args.seed)
    if os.environ.get("SLURM_ARRAY_TASK_ID") not in (None, str(index)):
        raise ValueError("source specificity array assignment and fixed seed differ")
    if not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise ValueError("source specificity requires the registered HPG RTX PRO 6000")
    filename = f"source-specificity-{args.seed}.private.json"
    output = args.stage / filename
    if output.exists() or output.is_symlink():
        raise ValueError("source specificity output already exists")
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            development.attention_type(WindowAttention), position_train=True)
        if (adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]
                or not exact_logits(projection, model.lm_head.weight[32:34])):
            raise ValueError("source specificity lost the registered reader or exact A/B projection")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        records = replay(cases, decisions, archived_stock, archived_combined, infer, hook,
                         raw_margins, exact_logits, native, "cuda")
    result = {"study": STUDY, "phase": "edited", "seed": args.seed, "array_index": index,
              "job_id": os.environ.get("SLURM_JOB_ID"), "paired_components": len(records), "nominee": NOMINEE,
              "layers": LAYERS, "worlds_per_case": held.WORLDS, "mirrors_per_world": held.MIRRORS,
              "protocol_sha256": stock.PROTOCOL_SHA256, **pins, "stock_logits_exact": True, "stock_margins_exact": True,
              "archived_stock_margins_exact": True, "archived_combined_cut_margins_exact": True,
              "same_value_replay_exact": True, "same_value_replay_components": len(records),
              "outside_receiver_words_exact": True, "records": records}
    with TemporaryDirectory(prefix=".pending-source-specificity-", dir=args.stage) as temporary:
        buffered = Path(temporary) / filename
        write_json(buffered, result)
        os.link(buffered, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "geometry-stage", "wire", "protocol", "development-receipt",
                 "edge-development-receipt", "archived-band-tape", "mass-match-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("geometry-manifest-sha256", "mass-match-receipt-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

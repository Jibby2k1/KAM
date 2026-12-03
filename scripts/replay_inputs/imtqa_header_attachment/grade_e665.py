"""Grade complete blinded score seals before joining the separate local owner key."""

from collections import Counter, defaultdict
import math
import struct
from importlib import metadata

import source_e665 as s


METRICS = ("strict_both_lanes", "strict_row_lane", "strict_column_lane", "stable_top1",
           "complete_at5", "strict_collision_impossible", "stable_top1_collision_impossible")


def exact_atoms(atoms, width):
    s.require(type(atoms) is list and len(atoms) == len(s.ARMS), "score-atom-arm-layout")
    for row in atoms:
        s.require(type(row) is list and len(row) == width and all(type(x) is int and x >= 0
                for x in row), "score-candidate-atom-layout")
    flat = {i for row in atoms for i in row}
    s.require(flat == set(range(len(flat))), "score-candidate-atom-domain")


def validate_scores(score, blind, widths):
    from rank_e665 import lexical_input

    s.require(type(score) is dict and score.keys() == {"scores", "atom_ids_by_table"}, "score-wire-schema")
    rows, tables = score["scores"], score["atom_ids_by_table"]
    s.require(type(rows) is list and len(rows) == len(widths) and type(tables) is list
              and len(tables) == len(blind["tables"]), "score-complete-roster")
    for bank_views, table in zip(blind["tables"], tables, strict=True):
        s.require(type(table) is list and len(table) == len(s.METHODS), "score-method-roster")
        for atoms in table:
            exact_atoms(atoms, len(bank_views[0]))
        s.require(table[0] == lexical_input(bank_views)[1], "lexical-atoms-independent-reconstruction")
        literal_e5 = {}
        for atom_row, payload_row in zip(table[1], bank_views, strict=True):
            for idx, fields in zip(atom_row, payload_row, strict=True):
                text_identity = s.wire(fields)
                s.require(literal_e5.setdefault(text_identity, idx) == idx,
                          "identical-carrier-literal-e5-atom-mismatch")
    for row, metadata, width in zip(rows, blind["requests"], widths, strict=True):
        s.require(type(row) is list and len(row) == len(s.METHODS), "score-request-methods")
        for method, atoms in zip(row, tables[metadata["table"]], strict=True):
            s.require(type(method) is list and len(method) == len(s.ARMS), "score-request-arms")
            seen = {}
            for arm, a_ids in zip(method, atoms, strict=True):
                s.require(type(arm) is list and len(arm) == width and all(
                    type(x) in (int, float) and math.isfinite(x) for x in arm
                ), "score-candidate-layout-or-finite")
                for value, idx in zip(arm, a_ids, strict=True):
                    bits = struct.pack("<d", value)
                    s.require(seen.setdefault(idx, bits) == bits, "identical-input-scores-not-exact")
    return rows


def check_key(keys, blind, widths):
    s.require(type(keys) is list and len(keys) == len(widths), "owner-key-complete-roster")
    table_components = {}
    for row, prompt, width in zip(keys, blind["requests"], widths, strict=True):
        s.require(type(row) is dict and row.keys() == {"target", "row_rivals", "column_rivals", "cluster"},
                  "owner-key-record-fields")
        target, cluster = row["target"], row["cluster"]
        s.require(type(target) is int and 0 <= target < width
                  and type(cluster) is int and 0 <= cluster < 111, "owner-key-source-ordinal")
        rr, cc = row["row_rivals"], row["column_rivals"]
        for lane in (rr, cc):
            s.require(type(lane) is list and lane and all(
                type(x) is int and 0 <= x < width and x != target for x in lane
            ) and lane == sorted(set(lane)), "owner-key-mechanical-rival-lane")
        s.require(not set(rr) & set(cc), "owner-key-overlapping-rival-lanes")
        s.require(table_components.setdefault(prompt["table"], cluster) == cluster,
                  "owner-key-component-parent")
    return table_components


def endpoints(scores, atom_rows, key):
    target, rr, cc = key["target"], key["row_rivals"], key["column_rivals"]
    row_strict = all(scores[target] > scores[idx] for idx in rr)
    col_strict = all(scores[target] > scores[idx] for idx in cc)
    rank = sum(score > scores[target] or (score == scores[target] and idx < target)
               for idx, score in enumerate(scores)) + 1
    strict_collision = any(atom_rows[idx] == atom_rows[target] for idx in (*rr, *cc))
    top1_collision = atom_rows[target] in atom_rows[:target]
    s.require(not (strict_collision and row_strict and col_strict)
              and not (top1_collision and rank == 1), "identical-input-impossibility-contradiction")
    return {
        "strict_both_lanes": row_strict and col_strict,
        "strict_row_lane": row_strict,
        "strict_column_lane": col_strict,
        "stable_top1": rank == 1,
        "complete_at5": rank <= 5,
        "strict_collision_impossible": strict_collision,
        "stable_top1_collision_impossible": top1_collision,
    }


def move_status(key, atoms):
    _, true, sham = atoms
    return (true[key["target"]] != sham[key["target"]]
            and all(any(true[idx] != sham[idx] for idx in key[axis])
                    for axis in ("row_rivals", "column_rivals")))


def means(values, table_components, draw_count, seed, use_components):
    import numpy as np
    per_table = {table: math.fsum(rows) / len(rows) for table, rows in values.items()}
    groups = defaultdict(list)
    for table, value in sorted(per_table.items()):
        groups[table_components[table] if use_components else table].append(value)
    sums = np.asarray([math.fsum(group) for group in groups.values()], dtype=np.float64)
    sizes = np.asarray([len(group) for group in groups.values()], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    sampled = rng.integers(0, len(groups), size=(draw_count, len(groups)))
    calls = sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    interval = np.quantile(calls, [0.025, 0.975], method="linear").tolist()
    return {"table_balanced_point": math.fsum(per_table.values()) / len(per_table),
            "percentile_95_interval": interval,
            "resampling_units": len(groups), "draws": draw_count, "seed": seed}


def analyze(blind, scores, keys, table_components, lock):
    per = defaultdict(Counter)
    per_table = defaultdict(lambda: defaultdict(Counter))
    responses = defaultdict(lambda: defaultdict(list))
    movement = Counter()
    engaged_tables = set()
    arm_offset = {name: i for i, name in enumerate(s.ARMS)}
    method_offset = {name: i for i, name in enumerate(s.METHODS)}
    contrasts = {"e5_true_minus_reassigned": ("e5", "true", "reassigned"),
                 "e5_true_minus_bare": ("e5", "true", "bare"),
                 "bm25_true_minus_reassigned": ("bm25", "true", "reassigned")}
    for q, key, candidate_scores in zip(blind["requests"], keys, scores["scores"], strict=True):
        table = q["table"]
        atoms = scores["atom_ids_by_table"][table]
        strict = {}
        for method, m in method_offset.items():
            _, true, sham = atoms[m]
            movement[method + "_cases_with_token_or_term_target_change"] += (
                true[key["target"]] != sham[key["target"]]
            )
            for arm, a in arm_offset.items():
                measures = endpoints(candidate_scores[m][a], atoms[m][a], key)
                strict[(method, arm)] = measures["strict_both_lanes"]
                per[(method, arm)].update(measures)
                per_table[(method, arm)][table].update(measures)
                per_table[(method, arm)][table]["n"] += 1
            engaged = move_status(key, atoms[m])
            movement[method + "_engaged_endpoints"] += engaged
            if method == "e5" and engaged:
                engaged_tables.add(table)
        for label, (method, a, b) in contrasts.items():
            responses[label][table].append(int(strict[(method, a)]) - int(strict[(method, b)]))

    desc = {}
    for key, measures in per.items():
        method, arm = key
        desc.setdefault(method, {})[arm] = {
            "whole_question_counts": dict(measures),
            "whole_denominator": len(keys),
            "table_balanced_fractions": {
                name: math.fsum(x[name] / x["n"] for x in per_table[key].values()) / len(table_components)
                for name in METRICS
            },
        }
    stats = lock["bootstrap"]
    paired = {}
    for label, values in responses.items():
        paired[label] = {
            "project_component_bootstrap": means(
                values, table_components, stats["draws"], stats["component_seed"], True),
            "table_bootstrap_sensitivity": means(
                values, table_components, stats["draws"], stats["table_seed"], False),
        }
    movement["e5_engaged_tables"] = len(engaged_tables)
    motion_pass = (movement["e5_engaged_endpoints"] >= lock["minimum_engaged_endpoints"]
                   and movement["e5_engaged_tables"] >= lock["minimum_engaged_tables"])
    primary = paired["e5_true_minus_reassigned"]["project_component_bootstrap"]
    signal = (motion_pass and primary["table_balanced_point"] >= 0.05
              and primary["percentile_95_interval"][0] > 0.0)
    return {
        "per_method_and_view": desc,
        "paired_strict_contrasts": paired,
        "movement": dict(movement),
        "project_dependence_components_represented": len(set(table_components.values())),
        "decision": {"exploratory_positive_signal": signal, "movement_gate_passed": motion_pass,
                     "minimum_engaged_endpoints": lock["minimum_engaged_endpoints"],
                     "minimum_engaged_tables": lock["minimum_engaged_tables"],
                     "strict_point_threshold": 0.05, "strict_paired_interval_lower_threshold": 0.0},
    }


def grade(worker, worker_sha, scored, score_sha, owner, key_sha, stage_pin, lock, dest):
    s.require_fresh(dest)
    blind_seal, blind, widths = s.load_blind(worker, worker_sha, stage_pin, lock)
    score_seal = s.read_safe(scored, s.SCORE_SAFE, score_sha)
    common = ("study", "scope", "stage_sha256", "e658_census_sha256", "arms",
              "endpoints", "tables", "candidate_occurrences_per_arm")
    s.require(all(score_seal[name] == blind_seal[name] for name in common)
              and score_seal["status"] == "sealed-blind-owner-local-scores"
              and score_seal["blind_receipt_sha256"] == worker_sha
              and score_seal["blind_private_sha256"] == blind_seal["private"]["sha256"]
              and score_seal["methods"] == list(s.METHODS)
              and score_seal["kept_owner_key_unopened"] is True
              and score_seal["no_raw_text_in_score"] is True
              and score_seal["encoder_revision"] == lock["encoder"]["revision"]
              and score_seal["encoder_packages"] == lock["encoder"]["packages"]
              and score_seal["cpu_threads"] == lock["encoder"]["cpu_threads"]
              and score_seal["canary"] == {"fixed_shape_repeat_exact": True,
                  "duplicate_token_row_exact": True, "distinct_generated_row_differs": True},
              "score-custody-or-runtime-binding")
    assets = score_seal["encoder_asset_hashes"]
    expected_assets = lock["encoder"]["assets"]
    s.require(type(assets) is dict and assets.keys() == expected_assets.keys()
              and all(all(assets[name].get(key) == value for key, value in spec.items())
                      for name, spec in expected_assets.items()), "score-asset-custody-binding")
    geometry = score_seal["token_geometry"]
    s.require(type(geometry["maximum_tokens_without_truncation"]) is int
              and 0 < geometry["maximum_tokens_without_truncation"] <= 512,
              "score-complete-token-coverage")
    scores = s.read_private(scored, s.SCORE, score_seal["private"])
    validate_scores(scores, blind, widths)

    key_seal = s.read_safe(owner, s.KEY_SAFE, key_sha)
    s.require(all(key_seal[name] == blind_seal[name] for name in common)
              and key_seal["status"] == "sealed-owner-key"
              and key_seal["e660_stop_sha256"] == lock["e660_stop_sha256"]
              and key_seal["blind_receipt_sha256"] == worker_sha, "owner-key-score-custody-binding")
    keys = s.read_private(owner, s.KEY, key_seal["private"])
    component_by_table = check_key(keys, blind, widths)

    safe = {**{name: blind_seal[name] for name in common},
            "status": "exploratory-development-graded",
            "blind_receipt_sha256": worker_sha, "score_receipt_sha256": score_sha,
            "owner_key_receipt_sha256": key_sha, "e660_stop_sha256": lock["e660_stop_sha256"],
            "all_scores_authenticated_before_key": True,
            "training_or_test_opened": False, "new_native_confirmation_authorized": False,
            "e658_e660_qualification_changed": False, "publisher_group_memberships_attested": False,
            "raw_text_or_rows_emitted": False, "encoder_revision": score_seal["encoder_revision"],
            "bootstrap_numpy_version": metadata.version("numpy"),
            "token_geometry": geometry, "motion_by_role_on_unique_tables":
            blind_seal["motion_by_role_on_unique_tables"],
            **analyze(blind, scores, keys, component_by_table, lock)}
    s.private_dir(dest)
    pin = s.write_private(dest / "grade.safe.json", s.wire(safe))["sha256"]
    return {"status": safe["status"], "grade_receipt_sha256": pin,
            "exploratory_positive_signal": safe["decision"]["exploratory_positive_signal"]}

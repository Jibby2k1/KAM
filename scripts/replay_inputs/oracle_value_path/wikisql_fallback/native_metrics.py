"""Read owner-only outcome tapes and release aggregate WikiSQL results."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

PROTOCOL = "kam-wikisql-gold-flash-v1"
COMPACT_PROTOCOL = "kam-wikisql-compact-flash-v1"
COMPACT_VIEW = "aligned_short"
COMPACT_AUTHORIZATION = "short_oracle_replay_authorized"
SEEDS = (731201, 731211, 731221)
VIEWS = ("gold_short", "gold_8k", "native_short", "native_8k")
ROLES = ("factual", "changed", "sham")
HELD = 48
ARMS = ("flash", "protected", "oracle", "sham", "dense_value_oracle", "dense_value_sham_same_route")
CONTRASTS = {
    "address_over_protected": ("oracle", "protected"),
    "address_over_address_sham": ("oracle", "sham"),
    "bridge_value_over_address": ("dense_value_oracle", "oracle"),
    "bridge_value_over_value_sham": ("dense_value_oracle", "dense_value_sham_same_route"),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def owner_read(path):
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("private input permissions failed")
    return read(path)


def write_fresh(path, data):
    if path.parent.is_symlink() or path.parent.stat().st_mode & 0o077:
        raise ValueError("output requires an owner-only directory")
    with path.open("x") as handle:
        json.dump(data, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")


def sign_margins(raw, labels):
    if (set(labels) != set(ROLES) or set(raw) != set(ROLES)
            or any(tuple(row) not in ((0, 1), (1, 0)) for row in labels.values())
            or list(labels["factual"]) != list(labels["sham"])
            or list(labels["factual"])[::-1] != list(labels["changed"])):
        raise ValueError("mirrored answer assignments failed")
    by_role = np.asarray([raw[role] for role in ROLES], dtype=np.float64)
    if by_role.shape != (3, 2) or not np.isfinite(by_role).all():
        raise ValueError("each world requires two finite margins")
    signs = np.asarray([labels[role] for role in ROLES], dtype=np.float64) * 2 - 1
    return by_role * signs


def summarize_panel(signed, draws):
    world_correct = (signed > 0).all(axis=-1)
    follow = world_correct[:, :, :2].all(axis=-1)
    complete = world_correct.all(axis=-1)
    factual, sham = world_correct[:, :, 0], world_correct[:, :, 2]
    factual_n = int(factual.sum())
    return {
        "follow_mean": float(follow.mean()), "follow_count": int(follow.sum()),
        "follow_count_by_seed": follow.sum(axis=1).tolist(),
        "follow_95_interval": interval(follow.mean(axis=0), draws),
        "strict_world_accuracy": dict(zip(ROLES, world_correct.mean(axis=(0, 1)).tolist(), strict=True)),
        "sham_given_factual_correct": float((factual & sham).sum() / factual_n) if factual_n else None,
        "sham_factual_correct_count": factual_n,
        "all_six_accuracy": float(complete.mean()),
        "all_six_count": int(complete.sum()),
        "mean_signed_margin": float(signed.mean()),
        "mean_gold_nll": float(np.logaddexp(0, -signed).mean()),
        "factual_changed_margin": float(signed[:, :, :2].mean()),
    }


def interval(per_group, draws):
    samples = np.asarray(per_group, dtype=np.float64)[draws].mean(axis=1)
    return np.quantile(samples, (.025, .975)).tolist()


def prefix_tables(tapes, layout_digest, layout_rows, protocol, reference_field):
    expected_ids = tuple(row["id"] for row in layout_rows)
    if len(expected_ids) != HELD or len(set(expected_ids)) != HELD:
        raise ValueError("expected the complete held layout")
    if tuple(tape["seed"] for tape in tapes) != SEEDS:
        raise ValueError("unexpected frozen seed roster")
    rows = []
    for tape in tapes:
        if tape["protocol"] != protocol or tape["layout_manifest_sha256"] != layout_digest:
            raise ValueError("score tape does not bind to the frozen layout")
        if set(tape[reference_field]) != set(expected_ids):
            raise ValueError("expected all held native Flash tapes")
        current = tape["records"]
        if tuple(row["id"] for row in current) != expected_ids:
            raise ValueError("score tapes must preserve sealed scene order")
        rows.append(current)
    return rows


def competence(tapes, layout_digest, layout_keys, *, protocol=PROTOCOL, views=VIEWS,
               primary_view="gold_8k", reference_field="native_8k_margins",
               authorization_field="oracle_replay_authorized"):
    rows = prefix_tables(tapes, layout_digest, layout_keys, protocol, reference_field)
    families = tuple(key["family"] for key in layout_keys)
    if len(set(families)) != HELD:
        raise ValueError("held groups must be independent source components")
    draws = np.random.default_rng(930143).integers(HELD, size=(20_000, HELD))
    results = {}
    for view in views:
        panel = []
        for seed_rows in rows:
            per_seed = []
            for row, key in zip(seed_rows, layout_keys, strict=True):
                labels = {world["role"]: world["expected"] for world in key["worlds"]}
                values = dict(zip(labels, row["views"][view], strict=True))
                if view.startswith("gold") and values["factual"] != values["sham"]:
                    raise ValueError("identical gold and sham paths produced different logits")
                per_seed.append(sign_margins(values, labels))
            panel.append(per_seed)
        results[view] = summarize_panel(np.asarray(panel), draws)
    primary = results[primary_view]
    seed_count = sum(count >= 32 for count in primary["follow_count_by_seed"])
    authorized = (primary["follow_count"] >= 96 and seed_count >= 2
                  and primary["follow_95_interval"][0] > .5)
    return {"protocol": protocol, "layout_manifest_sha256": layout_digest, "seeds": list(SEEDS),
            "held_pairs": HELD, "jobs": [tape["job_id"] for tape in tapes],
            "views": results, "overt_sham_absent_from_gold_projection": any(view.startswith("gold") for view in views),
            authorization_field: authorized,
            "gate": {"view": primary_view, "minimum_follow_count_of_144": 96,
                     "minimum_count_of_48_per_seed": 32, "minimum_seeds": 2,
                     "lower_95_bound_strictly_above": .5}}


def replay(tapes, layout_digest, layout_keys, *, protocol="kam-wikisql-native-oracle-value-v1"):
    if tuple(tape["seed"] for tape in tapes) != SEEDS:
        raise ValueError("unexpected intervention seed roster")
    labels = {key["id"]: {world["role"]: world["expected"] for world in key["worlds"]}
              for key in layout_keys}
    index, excluded, baseline_index = [], [], []
    for tape in tapes:
        if tape["protocol"] != protocol or tape["layout_manifest_sha256"] != layout_digest:
            raise ValueError("replay did not bind to the frozen model wire")
        records = {row["id"]: row for row in tape["records"]}
        missed = set(tape["unavailable"])
        if (len(records) != len(tape["records"]) or len(missed) != len(tape["unavailable"])
                or set(records) & missed or set(records) | missed != set(labels)):
            raise ValueError("unaccounted replay groups")
        index.append(records)
        excluded.append(len(missed))
        baselines = {row["id"]: row for row in tape["baseline_records"]}
        if len(baselines) != len(tape["baseline_records"]) or set(baselines) != set(labels):
            raise ValueError("stock baselines must cover the complete source roster")
        for key, row in records.items():
            if any(row["raw_margins"][arm] != baselines[key]["raw_margins"][arm]
                   for arm in ("flash", "protected")):
                raise ValueError("stock baseline changed across replay rosters")
        baseline_index.append(baselines)
    common = [key["id"] for key in layout_keys if all(key["id"] in table for table in index)]
    if not common:
        raise ValueError("no case admits all matched branches")
    draws = np.random.default_rng(930155).integers(len(common), size=(20_000, len(common)))
    panels = {}
    for arm in ARMS:
        panels[arm] = np.asarray([[sign_margins(table[key]["raw_margins"][arm], labels[key])
                                   for key in common] for table in index])
    per_arm = {arm: summarize_panel(panel, draws) for arm, panel in panels.items()}
    full_draws = np.random.default_rng(930155).integers(HELD, size=(20_000, HELD))
    full_baseline_scores = {}
    for arm in ("flash", "protected"):
        panel = [[sign_margins(row[key]["raw_margins"][arm], labels[key]) for key in labels]
                 for row in baseline_index]
        full_baseline_scores[arm] = summarize_panel(np.asarray(panel), full_draws)
    contrasts = {}
    for name, (target, control) in CONTRASTS.items():
        follow = [(panels[arm][:, :, :2] > 0).all(axis=(2, 3)).astype(np.float64) for arm in (target, control)]
        delta = follow[0] - follow[1]
        margin = (panels[target][:, :, :2] - panels[control][:, :, :2]).mean(axis=-1).mean(axis=-1)
        contrasts[name] = {"follow_change": float(delta.mean()), "follow_95_interval": interval(delta.mean(0), draws),
                           "follow_change_by_seed": delta.mean(axis=1).tolist(),
                           "signed_margin_change": float(margin.mean()),
                           "signed_margin_95_interval": interval(margin.mean(0), draws)}
    audits = {}
    for arm in ARMS[2:]:
        samples = [table[key]["audits"][role][arm]
                   for table in index for key in common for role in ROLES]
        fields = ("head_writes_evaluated", "gold_insertions", "matched_foil_insertions",
                  "matched_value_head_rows", "unmatched_value_head_rows", "changed_head_writes",
                  "head_write_delta_l2_mean", "paired_value_blocks")
        audits[arm] = {field: float(np.mean([row[field] for row in samples]))
                       for field in fields if all(field in row for row in samples)}
    return {"protocol": protocol, "layout_manifest_sha256": layout_digest,
            "seeds": list(SEEDS), "jobs": [tape["job_id"] for tape in tapes], "planned_pairs": HELD,
            "common_pairs": len(common), "excluded_by_seed": excluded, "arms": per_arm,
            "full_roster_stock_baselines": full_baseline_scores,
            "contrasts": contrasts, "mean_intervention_diagnostics": audits}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("phase", choices=("competence", "intervention", "short_competence", "short-intervention"))
    args = parser.parse_args()
    stage = args.stage
    compact = args.phase.startswith("short")
    layout = "short" if compact else "layout"
    manifest = stage / f"{layout}.safe.json"
    keys = stage / f"{layout}.key.private.json"
    commitment = digest(manifest)
    if read(manifest)["key_sha256"] != digest(keys):
        raise ValueError("label file does not match its frozen commitment")
    labels = owner_read(keys)["rows"]
    tapes = [owner_read(stage / f"{args.phase}-{seed}.private.json") for seed in SEEDS]
    if args.phase.endswith("intervention"):
        gate = read(stage / ("short_competence.safe.json" if compact else "competence.safe.json"))
        field = COMPACT_AUTHORIZATION if compact else "oracle_replay_authorized"
        if gate[field] is not True or gate["layout_manifest_sha256"] != commitment:
            raise ValueError("matched replay was never authorized for this layout")
        result = replay(tapes, commitment, labels, protocol="kam-wikisql-compact-oracle-value-v1" if compact
                        else "kam-wikisql-native-oracle-value-v1")
    elif compact:
        result = competence(tapes, commitment, labels, protocol=COMPACT_PROTOCOL, views=(COMPACT_VIEW,),
                            primary_view=COMPACT_VIEW, reference_field="native_short_margins",
                            authorization_field=COMPACT_AUTHORIZATION)
    else:
        result = competence(tapes, commitment, labels)
    write_fresh(stage / f"{args.phase}.safe.json", result)


if __name__ == "__main__":
    main()

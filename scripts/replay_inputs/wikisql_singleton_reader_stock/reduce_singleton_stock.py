"""Aggregate-only WikiSQL stock engineering score from authenticated in-memory inputs.

The caller authenticates the protocol, sealed owner key, each blind result tape
and all exact terminal job receipts before exposing these normalized records.
"""

import math
import re

import numpy as np


PROTOCOL_SHA256 = "e1c34ebddfe19f92418b6aa3ec057baed3b74ddd77dacfd7a555eb90825dae98"
GEOMETRY_RECEIPT_SHA256 = "197a7d85e183c18e8aa581c4558fd2a918007ba09e275e09f3f223768fc96f78"
OWNER_STUDY = "kam-wikisql-singleton-stock-owner-key-v1"
OPTION_TOKENS = (32, 33)
TOKEN_VOCABULARY = 128256
STRATA = ("same_question_shell", "complement")
SHARDS = (0, 1, 2)
WORLDS = ("original", "swapped")
WORLDS_COUNT = 2
QUESTIONS_COUNT = 2
ORDERS_COUNT = 2
STRATUM_COUNT = 2
PER_STRATUM = 12
PER_SHARD_STRATUM = 4
DRAWS = 20_000
BOOTSTRAP_SEED = 708311
OWNER_ID = re.compile("[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_id(value):
    return isinstance(value, str) and OWNER_ID.fullmatch(value) is not None


def packed_list(value, size):
    return isinstance(value, (list, tuple)) and len(value) == size


def _score_tapes(worker_shards, shard_ids):
    require(type(worker_shards) is dict and set(worker_shards) == set(shard_ids),
            "worker shards differ from the locked roster")
    worker_views = {}
    for shard in shard_ids:
        rows = worker_shards[shard]
        require(packed_list(rows, PER_SHARD_STRATUM * STRATUM_COUNT * 12),
                "wrong worker view count in a shard")
        for row in rows:
            require(type(row) is dict and set(row) == {"id", "logits_ab", "argmax_token"},
                    "invalid normalized worker record")
            view_id = row["id"]
            require(is_id(view_id) and view_id not in worker_views, "invalid or repeated worker view")
            logits = row["logits_ab"]
            top = row["argmax_token"]
            require(packed_list(logits, 2) and all(type(x) in (int, float) and math.isfinite(x) for x in logits)
                    and type(top) is int and 0 <= top < TOKEN_VOCABULARY, "invalid worker scores or unrestricted argmax")
            a, b = logits
            # The native worker supplies represented FP32 words from BF16
            # forward. Preserve its FP32 choice subtraction before reduction.
            with np.errstate(over="ignore", invalid="ignore"):
                cast_a, cast_b = np.float32(a), np.float32(b)
                margin = float(cast_b - cast_a)
            require(math.isfinite(margin) and float(cast_a) == a and float(cast_b) == b, "logits differ from finite FP32 words")
            require((top != OPTION_TOKENS[0] or margin <= 0.) and
                    (top != OPTION_TOKENS[1] or margin > 0.),
                    "unrestricted A/B argmax contradicts the logits")
            worker_views[view_id] = (shard, margin, top)
    return worker_views


def _family_views(families, worker_views, strata, shard_ids):
    require(packed_list(families, PER_STRATUM * STRATUM_COUNT), "expected complete fixed roster of 24")
    groups = {}
    visited = set()
    occupied = dict.fromkeys(((stratum, shard) for stratum in strata for shard in shard_ids), 0)

    def use(view_id, shard):
        require(is_id(view_id) and view_id in worker_views and view_id not in visited,
                "missing, foreign or reused view in owner join")
        admitted_shard, margin, top = worker_views[view_id]
        require(admitted_shard == shard, "owner view was returned by the wrong shard")
        visited.add(view_id)
        return margin, top

    def orient(gold, reader):
        margin, top = reader
        sign = 1 if gold == OPTION_TOKENS[1] else -1
        return sign * margin, top in OPTION_TOKENS, top == gold

    for family in families:
        require(type(family) is dict and set(family) == {"id", "stratum", "shard", "table", "neutral"},
                "invalid normalized owner component")
        family_id, stratum, shard = (family[k] for k in ("id", "stratum", "shard"))
        require(is_id(family_id) and family_id not in groups and (stratum, shard) in occupied,
                "unknown owner stratum or shard or repeated component")
        occupied[stratum, shard] += 1
        table, neutral = family["table"], family["neutral"]
        require(packed_list(table, WORLDS_COUNT) and all(packed_list(world, QUESTIONS_COUNT) for world in table)
                and packed_list(neutral, QUESTIONS_COUNT), "invalid owner world/question layout")
        normalized = {key: [] for key in ("original", "swapped", "neutral_original", "neutral_swapped")}
        for question in range(QUESTIONS_COUNT):
            require(all(packed_list(world[question], ORDERS_COUNT) for world in table)
                    and packed_list(neutral[question], ORDERS_COUNT), "invalid owner option mirror layout")
            for order in range(ORDERS_COUNT):
                cells = [world[question][order] for world in table]
                require(all(type(cell) is dict and set(cell) == {"id", "gold_token"} for cell in cells),
                        "invalid owner table view")
                gold = [cell["gold_token"] for cell in cells]
                require(all(type(tok) is int and tok in OPTION_TOKENS for tok in gold) and gold[0] != gold[1],
                        "table swap must exchange both option identities")
                shared = use(neutral[question][order], shard)
                check_neutral = []
                for world_index, world_name in enumerate(WORLDS):
                    normalized[world_name].append(orient(gold[world_index], use(cells[world_index]["id"], shard)))
                    neutral_score = orient(gold[world_index], shared)
                    check_neutral.append(neutral_score[0])
                    normalized[f"neutral_{world_name}"].append(neutral_score)
                require(check_neutral[0] + check_neutral[1] == 0., "shared neutral margin did not exactly cancel")
            require(all(world[question][0]["gold_token"] != world[question][1]["gold_token"] for world in table),
                    "owner mirrored option labels did not exchange")
        groups[family_id] = (stratum, normalized)
    require(len(visited) == len(worker_views), "unclaimed worker views")
    require(set(occupied.values()) == {PER_SHARD_STRATUM}, "owner strata do not have four families per shard")
    return groups


def _readout(rows):
    margins = np.array([[view[0] for view in family] for family in rows], dtype=np.float64)
    allowed = np.array([[view[1] for view in family] for family in rows], dtype=bool)
    exact = np.array([[view[2] for view in family] for family in rows], dtype=bool)
    positive = margins > 0
    decided = margins != 0
    choices = positive.reshape((-1, 2))
    pair_evaluable = decided.reshape((-1, 2)).all(axis=-1)
    order_consistent = pair_evaluable & (choices[:, 0] == choices[:, 1])
    both_label_top = allowed.reshape((-1, 2)).all(axis=-1)
    exact_by_order = exact.reshape((-1, 2))
    unrestricted_consistent = both_label_top & (exact_by_order[:, 0] == exact_by_order[:, 1])
    return {"views": margins.size, "families": len(margins),
            "choice_exact": int(positive.sum()), "choice_accuracy": float(positive.mean()),
            "strict_family_exact": int(positive.all(axis=1).sum()),
            "strict_family_accuracy": float(positive.all(axis=1).mean()),
            "choice_ties": int((~decided).sum()), "unrestricted_off_label": int((~allowed).sum()),
            "unrestricted_exact": int(exact.sum()), "unrestricted_accuracy": float(exact.mean()),
            "same_choice_after_option_mirror": int(order_consistent.sum()),
            "mutually_nontied_mirror_pairs": int(pair_evaluable.sum()), "all_mirror_pairs": len(choices),
            "same_unrestricted_label_after_option_mirror": int(unrestricted_consistent.sum()),
            "both_unrestricted_on_label_mirror_pairs": int(both_label_top.sum()),
            "mean_signed_margin": float(margins.mean())}


def _summarize(groups):
    original = [row["original"] for row in groups]
    swapped = [row["swapped"] for row in groups]
    both = [o + s for o, s in zip(original, swapped, strict=True)]
    neutral0 = [row["neutral_original"] for row in groups]
    neutral1 = [row["neutral_swapped"] for row in groups]
    result = {"original": _readout(original), "swapped": _readout(swapped),
              "joint": _readout(both),
              "shared_neutral_against_original": _readout(neutral0),
              "shared_neutral_against_swapped": _readout(neutral1)}
    cancel = result["shared_neutral_against_original"]["mean_signed_margin"] + result[
        "shared_neutral_against_swapped"]["mean_signed_margin"]
    require(cancel == 0., "neutral aggregates did not exactly cancel")
    result["shared_neutral_margin_sum"] = cancel
    return result


def _bootstrap(by_stratum):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = np.zeros(DRAWS, dtype=np.float64)
    stratum_means = []
    for families in by_stratum:
        article = np.array([
            np.mean([m for world in WORLDS for m, _, _ in row[world]]) for row in families
        ], dtype=np.float64)
        indices = rng.integers(0, len(article), size=(DRAWS, len(article)))
        draws += 0.5 * article[indices].mean(axis=1)
        stratum_means.append(float(article.mean()))
    return {"equal_stratum_mean": float(np.mean(stratum_means)),
            "pointwise_interval95": np.quantile(draws, [0.025, 0.975], method="linear").tolist(),
            "decision_estimand": "equal_stratum_mean_of_family_mean_signed_table_log_odds",
            "bootstrap_draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED}


def _score_normalized(families, worker_shards):
    worker_views = _score_tapes(worker_shards, SHARDS)
    groups = _family_views(families, worker_views, STRATA, SHARDS)
    by_stratum = [[row for key, row in groups.values() if key == stratum] for stratum in STRATA]
    total = _summarize([row for _, row in groups.values()])
    split = {key: _summarize(rows) for key, rows in zip(STRATA, by_stratum, strict=True)}
    endpoint = _bootstrap(by_stratum)
    criteria = {
        "joint_at_least_12_of_24": total["joint"]["strict_family_exact"] >= 12,
        "joint_at_least_5_of_12_in_each_stratum": all(
            row["joint"]["strict_family_exact"] >= 5 for row in split.values()),
        "equal_stratum_interval_lower_positive": endpoint["pointwise_interval95"][0] > 0.,
    }
    return {"study": "kam-wikisql-singleton-reader-stock-statistics-v1", "protocol_sha256": PROTOCOL_SHA256,
            "families": len(groups), "physical_neutral_views_reused_between_worlds": len(groups) * 4,
            "pooled": total, "stratified": split, "signed_table_margin": endpoint, "criteria": criteria,
            "decision": "reader-competency-pass" if all(criteria.values()) else "reader-competency-miss"}


def _normalize_owner(owner_key):
    require(type(owner_key) is dict and set(owner_key) == {
        "study", "protocol_sha256", "geometry_receipt_sha256", "option_token_ids", "cases"
    }, "invalid owner key schema")
    require(owner_key["study"] == OWNER_STUDY and owner_key["protocol_sha256"] == PROTOCOL_SHA256
            and owner_key["geometry_receipt_sha256"] == GEOMETRY_RECEIPT_SHA256
            and owner_key["option_token_ids"] == list(OPTION_TOKENS), "owner key authority differs")
    cases = owner_key["cases"]
    require(packed_list(cases, PER_STRATUM * STRATUM_COUNT), "incomplete immutable owner case roster")
    families, view_parent, commitments = [], {}, set()
    for case in cases:
        require(type(case) is dict and set(case) == {
            "case_id", "component_commitment", "shard_index", "stratum", "views"
        }, "invalid owner case schema")
        case_id, authority, shard, stratum = (case[k] for k in (
            "case_id", "component_commitment", "shard_index", "stratum"))
        require(is_id(case_id) and is_id(authority) and authority not in commitments
                and type(shard) is int and shard in SHARDS and stratum in STRATA,
                "invalid owner case identity, component, stratum or shard")
        commitments.add(authority)
        require(packed_list(case["views"], 12), "incomplete owner case views")
        by_slot = {}
        for view in case["views"]:
            require(type(view) is dict and set(view) == {
                "id", "kind", "question_index", "option_order", "worlds", "gold_token_by_world"
            }, "invalid owner view schema")
            view_id, question, option_order = (view[k] for k in ("id", "question_index", "option_order"))
            require(is_id(view_id) and view_id not in view_parent and type(question) is int
                    and question in (0, 1) and packed_list(option_order, 2)
                    and all(type(x) is int for x in option_order) and tuple(option_order) in ((0, 1), (1, 0)),
                    "invalid or duplicate owner view id, question or option order")
            labels, worlds = view["gold_token_by_world"], view["worlds"]
            require(type(labels) is dict and all(type(t) is int and t in OPTION_TOKENS for t in labels.values()),
                    "invalid owner gold token identities")
            if view["kind"] == "table":
                require(worlds in (["original"], ["swapped"]) and set(labels) == set(worlds),
                        "incorrect owner table-world authority")
                realm = worlds[0]
            else:
                require(view["kind"] == "shared_neutral" and worlds == list(WORLDS)
                        and set(labels) == set(WORLDS), "incorrect owner neutral-world authority")
                realm = "neutral"
            slot = (realm, question, option_order[0])
            require(slot not in by_slot, "duplicate owner logical view slot")
            by_slot[slot] = view_id, labels
            view_parent[view_id] = case_id
        table, neutral = [[[] for _ in range(2)] for _ in WORLDS], [[], []]
        for question in (0, 1):
            for order in (0, 1):
                neutral_id, neutral_labels = by_slot["neutral", question, order]
                neutral[question].append(neutral_id)
                for i, world in enumerate(WORLDS):
                    view_id, label = by_slot[world, question, order]
                    require(label[world] == neutral_labels[world], "neutral and table orientation differs")
                    table[i][question].append({"id": view_id, "gold_token": label[world]})
        families.append({"id": case_id, "stratum": stratum, "shard": shard, "table": table, "neutral": neutral})
    return families, view_parent


def score(owner_key, worker_shards):
    """Consume the exact owner key and three lists of authenticated blind records.

    Index worker_shards by integers 0, 1, 2. Each raw record has case_id,
    id, a_logit, b_logit, and top1_token_id. The caller authenticates all
    files, protected custody and terminal GPU receipts before this call.
    No identifiers, rows or labels are included in the returned aggregate.
    """
    families, view_parent = _normalize_owner(owner_key)
    require(type(worker_shards) is dict and set(worker_shards) == set(SHARDS),
            "worker shard keys must be 0, 1, 2")
    normalized = {}
    for shard in SHARDS:
        rows = worker_shards[shard]
        require(packed_list(rows, 96), "unexpected blind record count")
        previous = ""
        normalized[shard] = []
        for row in rows:
            require(type(row) is dict and set(row) == {"case_id", "id", "a_logit", "b_logit", "top1_token_id"},
                    "invalid blind worker schema")
            view_id = row["id"]
            require(is_id(view_id) and view_id > previous and view_parent.get(view_id) == row["case_id"],
                    "blind case join mismatch or noncanonical wire order")
            previous = view_id
            normalized[shard].append({"id": view_id, "logits_ab": [row["a_logit"], row["b_logit"]],
                                      "argmax_token": row["top1_token_id"]})
    return _score_normalized(families, normalized)

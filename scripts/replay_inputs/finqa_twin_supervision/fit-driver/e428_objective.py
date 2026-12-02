"""Verified ordinal pair masks and all-pairs twin auxiliary training loss."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from e424_io import lines, need, pin, read_bytes, stable_json
from e426_model import cosine_logits
from match_e428_pairs import CALIPER, MAX_PER_COMPONENT, MINIMA, PAIR_FIELDS, PAIR_STUDY, best_match, candidates_for


LAMBDAS = (.125, .25, .5, 1.)


@dataclass(frozen=True)
class Targets:
    own: tuple
    rival: tuple
    background: tuple


def target_map(panel, pairs):
    frozen = cosine_logits(panel)
    answer = {}
    seen = Counter()
    audit_comparisons = Counter()
    previous = (-1, -1)
    for index, pair in enumerate(pairs):
        need(type(pair) is dict and set(pair) == PAIR_FIELDS and type(pair["pair_ordinal"]) is int
             and pair["pair_ordinal"] == index and type(pair["left"]) is type(pair["right"]) is int,
             "e428-aux-pair-ordinal-schema")
        a, b = pair["left"], pair["right"]
        need(0 <= a < b < panel.scope.questions and previous < (a, b) and a not in answer and b not in answer,
             "e428-aux-pair-order-and-disjointness")
        previous = a, b
        entry = candidates_for(panel, a, b)
        need(entry is not None, "e428-aux-invalid-exclusives")
        sa, sb, kinds, refs, pa, pb, available = entry
        group = panel.groups[a]
        seen[group] += 1
        need(seen[group] <= MAX_PER_COMPONENT, "e428-aux-group-cap")
        for ordinal, span, own, rivals, name in ((a, sa, pa, pb, "left_background"),
                                                (b, sb, pb, pa, "right_background")):
            background = pair[name]
            expect = best_match(frozen[span], kinds, refs, rivals, available)
            need(type(background) is list and all(type(i) is int for i in background)
                 and expect is not None and tuple(background) == expect, "e428-aux-background-exact-replay")
            answer[ordinal] = Targets(tuple(own), tuple(rivals), tuple(background))
            for p in own:
                for n in rivals:
                    audit_comparisons[f"{int(kinds[p])}/{int(kinds[n])}"] += 1
    return answer, len(seen), dict(audit_comparisons)


def read_targets(path, expected, panel, minima=MINIMA):
    need(path.is_dir() and not path.is_symlink()
         and {p.name for p in path.iterdir()} == {"twin-role.safe.json", "twin-pairs.private.jsonl"},
         "e428-aux-role-roster")
    safe = stable_json(read_bytes(path / "twin-role.safe.json", expected, 65536))
    scope = panel.scope
    n, g = minima[scope.role]
    count = safe["selected_pairs"]
    need(safe["study"] == PAIR_STUDY and safe["role"] == scope.role and safe["caliper"] == CALIPER
         and safe["program_answer_or_held_opened"] is False and safe["questions"] == scope.questions
         and safe["source_safe_sha256"] == scope.source and safe["blind_input_sha256"] == scope.wire
         and safe["upstream_support_sha256"] == scope.support and safe["e419_and_e424_pins"] == panel.pins
         and safe["eligible_for_fit"] is True and all(pin(safe[k]) for k in
                                                    ("owner_edge_receipt_sha256", "twin_pairs_sha256"))
         and type(count) is int and n <= count <= scope.questions // 2
         and safe["minimum_pairs"] == n and safe["minimum_components"] == g,
         "e428-aux-role-binding")
    raw = read_bytes(path / "twin-pairs.private.jsonl", safe["twin_pairs_sha256"], 2 * 1024**2)
    rows = lines(raw, count)
    targets, components, comparisons = target_map(panel, rows)
    need(components >= g and components == safe["pair_components"] and len(targets) == 2 * count
         and len(targets) == safe["active_query_ordinals"] and sum(comparisons.values()) == safe["directed_comparisons"]
         and comparisons == safe["directed_comparisons_by_positive_negative_type"], "e428-aux-census-replay")
    return targets, rows


def packed_updates(rows, targets):
    """Use one coordinate roster for both genuine and background arms."""
    row_ix, positive, real, control, weights = [], [], [], [], []
    found = 0
    for batch_row, ordinal in enumerate(rows):
        if ordinal not in targets:
            continue
        target = targets[ordinal]
        found += 1
        entries = len(target.own) * len(target.rival)
        weight = 1. / (entries * len(rows))
        for p in target.own:
            for r, b in zip(target.rival, target.background, strict=True):
                row_ix.append(batch_row)
                positive.append(p)
                real.append(r)
                control.append(b)
                weights.append(weight)
    shape = tuple(np.asarray(a, dtype=np.int64) for a in (row_ix, positive, real, control))
    return shape, np.asarray(weights, dtype=np.float32), found


def loss(torch, scores, update, role):
    need(role in ("genuine_twin", "matched_background"), "e428-aux-arm")
    index, weights, active_rows = update
    if not active_rows:
        return scores.new_zeros(())
    gather = [torch.as_tensor(a, device=scores.device) for a in index]
    row, positive, real, control = gather
    downside = real if role == "genuine_twin" else control
    differences = scores[row, downside] - scores[row, positive]
    weights = torch.as_tensor(weights, device=scores.device, dtype=scores.dtype)
    return (torch.nn.functional.softplus(differences) * weights).sum()


def twin_tuning(scores, offsets, supports, pairs):
    strict_count = joint_count = 0
    for pair in pairs:
        a, b = pair["left"], pair["right"]
        local = [(scores[offsets[q]:offsets[q+1]], set(supports[q])) for q in (a, b)]
        (sa, ga), (sb, gb) = local
        own, rival = sorted(ga - gb), sorted(gb - ga)
        strict = sa[own].min() > sa[rival].max() and sb[rival].min() > sb[own].max()
        full = all(g <= set(np.argsort(-s, kind="stable")[:3]) for s, g in local)
        strict_count += int(strict)
        joint_count += int(strict and full)
    return {"strict_exclusive_both": strict_count / len(pairs), "strict_and_complete_at_3": joint_count / len(pairs)}


def common_choice(nll_only, grid, seeds):
    chosen = []
    for strength in LAMBDAS:
        guarded = True
        for branch in ("genuine_twin", "matched_background"):
            differences = [grid[branch, strength, seed]["complete_at_3"] - nll_only[seed]["complete_at_3"]
                           for seed in seeds]
            guarded &= sum(differences) / len(seeds) >= -.01 - 1e-12 and min(differences) >= -.03 - 1e-12
        if guarded:
            ratings = [grid["genuine_twin", strength, seed] for seed in seeds]
            order = tuple(-sum(r[key] for r in ratings) for key in ("strict_exclusive_both", "strict_and_complete_at_3",
                                                                    "complete_at_3", "recall_at_3"))
            chosen.append((order, strength))
    return min(chosen)[1] if chosen else None

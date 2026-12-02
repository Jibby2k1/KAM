"""Seal exact type and frozen-cosine matched backgrounds for train-internal twins."""

from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path

import numpy as np

from e424_features import NATIVE, bundle
from e424_io import Stop, digest, encode, fresh_owner, lines, need, pin, read_bytes, stable_json, write_new
from e428_stage import verify_stage
from e426_model import cosine_logits
from project_e428_edges import EDGE_STUDY, PAIRS_FIELDS, ROLES

PAIR_STUDY = "kam-finqa-matched-twin-roles-e428-v1"
CALIPER = 1.
MAX_PER_COMPONENT = 2
MINIMA = {"fit": (120, 70), "tuning": (24, 16)}
PAIR_FIELDS = {"pair_ordinal", "left", "right", "left_background", "right_background"}


def read_edges(path, want, panel):
    safe = stable_json(read_bytes(path / "twin-edges.safe.json", want, 65536))
    scope = panel.scope
    count = safe["eligible_structural_edges"]
    fields = {"study", "role", "source_safe_sha256", "blind_input_sha256", "upstream_support_sha256",
              "questions", "eligible_structural_edges", "same_page_same_inventory_groups",
              "structural_edge_rejections", "ordinal_only", "program_answer_or_held_opened", "edges_sha256"}
    need(set(safe) == fields and safe["study"] == EDGE_STUDY and safe["role"] == scope.role
         and safe["source_safe_sha256"] == scope.source and safe["blind_input_sha256"] == scope.wire
         and safe["upstream_support_sha256"] == scope.support and safe["questions"] == scope.questions
         and safe["ordinal_only"] is True and safe["program_answer_or_held_opened"] is False
         and type(count) is int and 0 <= count <= scope.questions * (scope.questions - 1) // 2,
         "e428-owner-edge-scope")
    if count == 0:
        need(safe["edges_sha256"] is None
             and {file.name for file in path.iterdir()} == {"twin-edges.safe.json"}, "e428-zero-edge-bundle")
        return []
    need({file.name for file in path.iterdir()} == {"twin-edges.safe.json", "twin-edges.private.jsonl"},
         "e428-edge-bundle-roster")
    raw = read_bytes(path / "twin-edges.private.jsonl", safe["edges_sha256"], 16 * 1024**2)
    return parse_edges(lines(raw, count), panel.scope.questions)


def parse_edges(rows, nrows):
    result = []
    for i, row in enumerate(rows):
        need(type(row) is dict and set(row) == PAIRS_FIELDS and type(row["edge_ordinal"]) is int
             and row["edge_ordinal"] == i and type(row["left"]) is type(row["right"]) is int
             and 0 <= row["left"] < row["right"] < nrows, "e428-ordinal-edge-shape")
        edge = (row["left"], row["right"])
        need(not result or result[-1] < edge, "e428-edge-order-or-duplicate")
        result.append(edge)
    return result


def candidates_for(panel, a, b):
    sa, sb = (slice(*panel.offsets[i:i + 2]) for i in (a, b))
    gold_a, gold_b = (set(panel.supports[i]) for i in (a, b))
    types, refs = panel.kinds[sa], panel.kref[sa]
    need(panel.groups[a] == panel.groups[b] and np.array_equal(types, panel.kinds[sb])
         and np.array_equal(refs, panel.kref[sb]) and len(gold_a) == len(gold_b) <= 3
         and sum(types[i] for i in gold_a) == sum(types[i] for i in gold_b),
         "e428-same-pool-replay")
    only_a, only_b = sorted(gold_a - gold_b), sorted(gold_b - gold_a)
    need(only_a and len(only_a) == len(only_b), "e428-exclusive-support-replay")
    verify = [int(refs[i]) for i in (*only_a, *only_b)]
    if panel.qref[a] == panel.qref[b] or len(set(verify)) != len(verify):
        return None
    gold_refs = {int(refs[i]) for i in gold_a | gold_b}
    available = [j for j in range(len(types)) if int(refs[j]) not in gold_refs]
    return sa, sb, types, refs, only_a, only_b, available


def best_match(scores, kinds, refs, rivals, background):
    """Optimize max error, L1 error, and lexicographic ordinals over feasible injections."""
    choice = []
    for r in rivals:
        options = [(abs(float(scores[b] - scores[r])), b) for b in background if kinds[b] == kinds[r]]
        choice.append(sorted((d, b) for d, b in options if d <= CALIPER))
    if any(not choices for choices in choice):
        return None
    best = None

    def inspect(so_far, diffs, seen_refs):
        nonlocal best
        index = len(so_far)
        if index == len(choice):
            objective = (max(diffs), math.fsum(diffs), so_far)
            if best is None or objective < best:
                best = objective
            return
        for diff, candidate in choice[index]:
            if best is not None and diff > best[0]:
                break
            key = int(refs[candidate])
            if key not in seen_refs:
                inspect(so_far + (candidate,), diffs + (diff,), seen_refs | {key})

    inspect((), (), set())
    return None if best is None else best[2]


def gap_stats(gaps):
    n = len(gaps)
    if not n:
        return {"count": 0, "max_abs": None, "mean_abs": None, "rms": None, "signed_mean": None}
    return {"count": n, "max_abs": max(map(abs, gaps)), "mean_abs": math.fsum(map(abs, gaps)) / n,
            "rms": math.sqrt(math.fsum(val * val for val in gaps) / n), "signed_mean": math.fsum(gaps) / n}


def pairs_for(panel, edges, minima=MINIMA):
    role = panel.scope.role
    need(role in ROLES and panel.supports is not None and panel.groups is not None, "e428-train-role-only")
    logits = cosine_logits(panel)
    used, per_component, rejected, qualified = set(), Counter(), Counter(), 0
    gaps = {0: [], 1: []}
    types, arities, comparisons = Counter(), Counter(), Counter()
    rows = []
    for a, b in edges:
        data = candidates_for(panel, a, b)
        if data is None:
            rejected["duplicate_query_or_exclusive_reference"] += 1
            continue
        sa, sb, kinds, refs, only_a, only_b, background = data
        bg_a = best_match(logits[sa], kinds, refs, only_b, background)
        bg_b = best_match(logits[sb], kinds, refs, only_a, background)
        if bg_a is None or bg_b is None:
            rejected["no_bidirectional_within_caliper_injection"] += 1
            continue
        qualified += 1
        label = panel.groups[a]
        if a in used or b in used:
            rejected["greedy_row_already_used"] += 1
            continue
        if per_component[label] >= MAX_PER_COMPONENT:
            rejected["greedy_component_cap"] += 1
            continue
        rows.append({"pair_ordinal": len(rows), "left": a, "right": b,
                     "left_background": list(bg_a), "right_background": list(bg_b)})
        used.update((a, b))
        per_component[label] += 1
        for scores, positives, rivals, negs in ((logits[sa], only_a, only_b, bg_a),
                                               (logits[sb], only_b, only_a, bg_b)):
            arities[str(len(positives))] += 1
            for r, n in zip(rivals, negs, strict=True):
                typ = int(kinds[r])
                gaps[typ].append(float(scores[n] - scores[r]))
                types[str(typ)] += 1
                for p in positives:
                    comparisons[f"{int(kinds[p])}/{typ}"] += 1
    low_rows, low_components = minima[role]
    n_rows = len(rows)
    n_comp = len(per_component)
    summary = {"study": PAIR_STUDY, "role": role, "caliper": CALIPER,
               "source_safe_sha256": panel.scope.source, "blind_input_sha256": panel.scope.wire,
               "upstream_support_sha256": panel.scope.support, "e419_and_e424_pins": panel.pins,
               "questions": panel.scope.questions, "eligible_structural_edges": len(edges),
               "qualified_background_edges": qualified, "selected_pairs": n_rows, "pair_components": n_comp,
               "active_query_ordinals": 2 * n_rows, "directed_exclusive_arities": dict(arities),
               "negatives_by_type": dict(types), "directed_comparisons_by_positive_negative_type": dict(comparisons),
               "directed_comparisons": sum(comparisons.values()), "edge_rejections": dict(rejected),
               "hardness_gap": {str(key): gap_stats(value) for key, value in gaps.items()},
               "minimum_pairs": low_rows, "minimum_components": low_components,
               "eligible_for_fit": n_rows >= low_rows and n_comp >= low_components,
               "program_answer_or_held_opened": False}
    return rows, summary


def add_options(parser, role, pair_name):
    for name in ("bundle", f"{pair_name}-dir"):
        parser.add_argument(f"--{role}-{name}", required=True, type=Path)
    for name in ("token-receipt", "encoding", "label-receipt", pair_name):
        parser.add_argument(f"--{role}-{name}-sha256", required=True)


def read_panel(args, role):
    def v(suffix):
        return getattr(args, f"{role}_{suffix}")
    return bundle(v("bundle"), NATIVE[role], v("token_receipt_sha256"), v("encoding_sha256"),
                  v("label_receipt_sha256"))


def main(args):
    verify_stage(args.stage_sha256)
    panels = {role: read_panel(args, role) for role in ROLES}
    need(set(panels["fit"].groups).isdisjoint(panels["tuning"].groups), "e428-fit-tune-component-intersection")
    products = {}
    for role, panel in panels.items():
        edge_pin = getattr(args, f"{role}_edges_sha256")
        edges = read_edges(getattr(args, f"{role}_edges_dir"), edge_pin, panel)
        rows, summary = pairs_for(panel, edges)
        products[role] = rows, {**summary, "owner_edge_receipt_sha256": edge_pin}
    fresh_owner(args.output)
    output = {}
    for role, (rows, summary) in products.items():
        folder = args.output / role
        fresh_owner(folder)
        raw = b"".join(map(encode, rows))
        data_pin = write_new(folder / "twin-pairs.private.jsonl", raw) if raw else None
        receipt_pin = write_new(folder / "twin-role.safe.json", encode({**summary, "twin_pairs_sha256": data_pin}))
        output[role] = {"twin_role_receipt_sha256": receipt_pin, "selected_pairs": summary["selected_pairs"],
                        "pair_components": summary["pair_components"], "eligible_for_fit": summary["eligible_for_fit"]}
    print(encode(output).decode(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ROLES:
        add_options(parser, name, "edges")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage-sha256", required=True)
    try:
        main(parser.parse_args())
    except (Stop, OSError, KeyError, ValueError, TypeError):
        raise SystemExit("e428-numeric-pair-projection-stopped") from None

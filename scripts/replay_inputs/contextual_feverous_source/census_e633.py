"""Replay an E626 development table census with role-blind header anchors."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import geometry_e633 as geometry


HERE = Path(__file__).resolve().parent
PROSPECT = "ed8b3d9d03347b9c18e2163c30d931213c5fda78aff43b907750e113396d9a82"
PARENT = "dddb9b5aa3b3c8ef25cd7297a8aac5b4855177a5c0f54ef1044ac93ae96f27df"
PARENT_STAGE = "46b198768a2f487545e3f6da7efe0562b1ff5dd1daba3ea60898769a0059f155"
MEMBERS = {"PROSPECTIVE_E633.md", "README.md", "geometry_e633.py", "census_e633.py",
           "fixture_e633.py", "generated.safe.json"}
LANES = ("address", "bare", "type_context", "text_context")


def need(check, tag):
    if not check:
        raise ValueError("e633-" + tag)


def digest(data):
    return sha256(data).hexdigest()


def verify_stage(pin):
    raw = (HERE / "E633_STAGE.sha256").read_bytes()
    need(digest(raw) == pin, "stage-pin")
    seen = set()
    for line in raw.decode("ascii").splitlines():
        expected, name = line.split("  ")
        need(name in MEMBERS - seen, "stage-path")
        path = HERE / name
        need(path.resolve(strict=True) == path and path.stat().st_size < 20000
             and digest(path.read_bytes()) == expected, "stage member")
        seen.add(name)
    need(seen == MEMBERS and digest((HERE / "PROSPECTIVE_E633.md").read_bytes()) == PROSPECT,
         "stage-complete")


def joined_endpoints(old, original, materialized, banks, tainted):
    identity_counts = Counter(old.prior.canon(annotation.text) for annotation in original.values())
    by_table = defaultdict(list)
    for claim_id, annotation in original.items():
        identity = old.prior.canon(annotation.text)
        table, endpoint, _ = old.prior.candidate(claim_id, identity, annotation.verdict,
                                               annotation.alternatives, identity_counts[identity] > 1)
        if endpoint is None or materialized.get(claim_id) != ({table}, True):
            continue
        if table in tainted or table not in banks:
            continue
        choices = old.support_ordinals(annotation, banks[table], table)
        if choices is not None:
            by_table[table].append(old.VisibleEndpoint(
                claim_id, endpoint.verdict, choices, frozenset().union(*choices)))
    return by_table


def qualified(old, bank, a, b, allowed):
    blocked = frozenset(range(bank.width)) - allowed
    alternative_bank = old.Bank(bank.rows, bank.by_coordinate, blocked, bank.alias_commitment)
    direct = old.direct_choices(a, b, alternative_bank)
    mask = old.mask_choices(a, b, alternative_bank)
    need(direct == mask, "set-mask")
    return direct


def measure(old, annotation_data, processed_data, expected_rows):
    original = old.annotations(annotation_data, expected_rows)
    _, materialized, banks, tainted, entries = old.carrier(processed_data, original)
    graph, _ = old.annotation_graph(original, entries)
    by_table = joined_endpoints(old, original, materialized, banks, tainted)
    all_counts = Counter()
    projections = Counter()
    strict_components = {name: set() for name in LANES}
    strong_components = {name: set() for name in LANES}
    typed_context_strict = set()
    typed_context_strong = set()
    pair_picks = {}
    for table, endpoints in by_table.items():
        bank = banks[table]
        vertex = graph.root(old.prior.canon(table[0]))
        masks, anchors, fallback = geometry.eligible_masks(bank.rows, old.bare)
        projections["qualified_endpoint_tables"] += 1
        projections["fallback_layout_tables"] += fallback
        projections["physical_candidate_slots"] += bank.width
        projections["cells_with_row_anchor"] += sum(bool(a) for a, _ in anchors)
        projections["cells_with_column_anchor"] += sum(bool(b) for _, b in anchors)
        projections["ambiguous_cells_resolved_by_text_context"] += len(masks[2] - masks[0])
        projections["ambiguous_cells_resolved_by_type"] += len(masks[1] - masks[0])
        lane_masks = (frozenset(range(bank.width)), *masks)
        for a, b in combinations(sorted(endpoints, key=lambda p: p.claim_id), 2):
            if a.verdict != b.verdict:
                all_counts["opposite_verdict"] += 1
                continue
            all_counts["same_verdict"] += 1
            if bank.width - len(a.positives | b.positives) < 2:
                all_counts["two_background_cells_missing"] += 1
                continue
            all_counts["pairs_verified_each_lane"] += 1
            for name, allowed in zip(LANES, lane_masks):
                _, lane, left_type, right_type = qualified(old, bank, a, b, allowed)
                if lane:
                    strict_components[name].add(vertex)
                    all_counts[f"{name}_pairs"] += 1
                if any(size >= 2 for size, _, _ in lane):
                    strong_components[name].add(vertex)
                if name == "text_context" and (left_type or right_type):
                    typed_context_strict.add(vertex)
                    if any(size >= 2 for size, _, _ in (*left_type, *right_type)):
                        typed_context_strong.add(vertex)
                if name == "text_context":
                    for count, i, j in lane:
                        priority = (count < 2, digest(old.prior.encoded([table, a.claim_id, b.claim_id, i, j])))
                        arities = [min(map(len, endpoint.choices)) for endpoint in (a, b)]
                        if vertex not in pair_picks or priority < pair_picks[vertex][0]:
                            pair_picks[vertex] = (priority, arities)
    for lane in ("type_context", "text_context"):
        need(strict_components["bare"] <= strict_components[lane] <= strict_components["address"],
             "strict-refinement")
        need(strong_components["bare"] <= strong_components[lane] <= strong_components["address"],
             "strong-refinement")
    need(pair_picks.keys() == strict_components["text_context"], "whole-context-roster")
    arities = [n for _, pair in pair_picks.values() for n in pair]
    return {
        "original_annotation_rows": len(original),
        "physical_context_checks": dict(projections),
        "pair_checks": dict(all_counts),
        "capacity": {name: {"strict": len(strict_components[name]), "strong": len(strong_components[name])}
                     for name in LANES},
        "text_context_same_type_strict": len(typed_context_strict),
        "text_context_same_type_strong": len(typed_context_strong),
        "text_context_additional_strict_components": len(strict_components["text_context"] - strict_components["bare"]),
        "text_context_additional_strong_components": len(strong_components["text_context"] - strong_components["bare"]),
        "endpoint_feasible_at_5": sum(arity <= 5 for arity in arities),
        "endpoint_feasible_at_25": sum(arity <= 25 for arity in arities),
        "text_context_selected_scope_sha256": digest(old.prior.encoded(sorted(key[1] for key, _ in pair_picks.values()))),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256", required=True)
    for name in ("old-stage", "e626-safe", "validation-dir", "e622-safe", "e624-method", "e625-safe",
                 "carrier", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    try:
        verify_stage(args.stage_sha256)
        need(args.old_stage.resolve(strict=True) == args.old_stage
             and digest((args.old_stage / "E626_STAGE.sha256").read_bytes()) == PARENT_STAGE,
             "ancestor-stage")
        sys.path.insert(0, str(args.old_stage))
        import census_e626 as old
        old.stage(PARENT_STAGE)
        raw = old.prior.read(args.e626_safe, 32_768)
        need(digest(raw) == PARENT, "exact-bare-result")
        parent = old.prior.from_json(raw)
        annotations, carrier = old.protected_inputs(args)
        need(old.commission(annotations, carrier, 7890) == parent["result"], "exact-original-full-result")
        result = measure(old, annotations, carrier, 7890)
        for suffix in ("strict", "strong"):
            need(result["capacity"]["address"][suffix] == parent["result"]["capacity_counts"][f"address_{suffix}"]["component"]
                 and result["capacity"]["bare"][suffix] == parent["result"]["capacity_counts"][f"primary_{suffix}"]["component"],
                 "exact-address-and-bare-relationship")
        context = result["capacity"]["text_context"]
        safe = {"study": "kam-e633-contextual-cell-source-v1", "stage_sha256": args.stage_sha256,
                "protocol_sha256": PROSPECT, "parent_e626_safe_sha256": PARENT,
                "parent_exact_replayed": True, "raw_or_identity_emitted": False, "model_opened": False,
                "train_or_blind_test_opened": False, "minimum_strict_strong_additional": [24, 8, 8],
                "context_gate_passed": context["strict"] >= 24 and context["strong"] >= 8
                and result["text_context_additional_strict_components"] >= 8, "result": result}
        payload = old.prior.encoded(safe)
        old.prior.write(args.output, payload)
        print(digest(payload))
    except (ValueError, OSError, KeyError, TypeError):
        raise SystemExit("e633-development-census-stop") from None


if __name__ == "__main__":
    main()

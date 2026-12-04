"""Owner-only post-hoc MAVEN choice analysis from existing sealed completions."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import importlib
from pathlib import Path
import sys

STUDY = "kam-maven-witness-descriptive-option-audit-v1"
PINS = {
    "grade_reviewers.py": "6762dae9bd85cf3d3d4d39d91ec2ece7ef41e2e43005fcc6d195517b30e39996",
    "witness_common.py": "24dd616ba483eddd50b8e60e52911c81fd5a42ceebf0e14d9045d2aa5e1db7e2",
    "witness_grammar.py": "1b8c32b1bd2ff7e47004ccdd5b07bc4d3c75760514498a417992d428d5064ce4",
    "review_worker.py": "2ad72b5d57d0b6d2f9236268b66280705697cdcc8fd71105e9309866daccea59",
}
SCOPES = ("total", "hard", "other")
ANCHOR_KINDS = ("stable_correct", "stable_incorrect", "same_slot_order_sensitive", "at_least_one_abstention",
                "other_nondecisive")
FAMILY_KINDS = ("same_entity_both_stable", "followed_marked_anchor_both_stable", "fully_reversed_both_stable",
                "one_or_both_anchors_unstable")
ORDER_KINDS = ("same_entity_both_decisive", "followed_marked_anchor_both_decisive", "fully_reversed_both_decisive",
               "at_least_one_abstention", "other_nondecisive")
SLOT_KINDS = ("chose_A", "chose_B", "abstention", "other_nondecisive")
QUOTE_KINDS = ("choice_correct_views", "correct_choice_with_valid_trigger", "correct_choice_with_valid_entity",
               "correct_choice_with_both_valid_quotes", "choice_correct_all_four_families", "quote_complete_families")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_registered_grader(path):
    for name, pin in PINS.items():
        need(sha256((path / name).read_bytes()).hexdigest() == pin, "registered-grader-source-mismatch")
    sys.path.insert(0, str(path))
    grader = importlib.import_module("grade_reviewers")
    for name in PINS:
        module = importlib.import_module(Path(name).stem)
        need(Path(module.__file__).resolve() == (path / name).resolve(), "unexpected-imported-grader-source")
    return grader


@dataclass(frozen=True)
class Vote:
    slot: int | None
    entity: int | None
    position_zero_entity: int
    correct: bool
    disposition: str
    trigger_valid: bool
    entity_valid: bool
    witness_valid: bool


def vote(grader, case, anchor, request, expected, prediction):
    check = grader.grade_view(request["article"].encode(), prediction, expected, case["anchors"][anchor],
                              case["anchors"][1-anchor], case["entities"][anchor]["mention_extents"],
                              case["entities"][1-anchor]["mention_extents"])
    order = anchor if expected == 0 else 1 - anchor
    slot, entity = None, None
    if check["disposition"] == "answered":
        record = grader.common.response(prediction["completion"])
        need(record["answer"] in ("A", "B"), "decisive-registered-view-without-discrete-choice")
        slot = "AB".index(record["answer"])
        entity = order if slot == 0 else 1 - order
    need(check["correct"] == (entity == anchor) and not (check["valid_witness"] and not check["correct"]),
         "choice-does-not-reproduce-registered-orientation")
    return Vote(slot, entity, order, check["correct"], check["disposition"], check["trigger"] == "valid",
                check["entity"] == "valid", check["valid_witness"])


def anchor_choice(first, second, anchor):
    need(first.position_zero_entity == 1 - second.position_zero_entity, "anchor-option-order-not-complementary")
    if first.entity is not None and second.entity is not None:
        stable = first.entity == second.entity
        need(stable == (first.slot != second.slot), "inconsistent-mirror-slot-identity")
        if stable:
            return ("stable_correct" if first.entity == anchor else "stable_incorrect"), first.entity
        return "same_slot_order_sensitive", None
    if "abstention" in (first.disposition, second.disposition):
        return "at_least_one_abstention", None
    return "other_nondecisive", None


def family_kind(first_entity, second_entity):
    if first_entity is None or second_entity is None:
        return "one_or_both_anchors_unstable"
    if first_entity == second_entity:
        return "same_entity_both_stable"
    return "followed_marked_anchor_both_stable" if first_entity == 0 else "fully_reversed_both_stable"


def same_display_order(votes, shown_first):
    selected = [[view for view in pair if view.position_zero_entity == shown_first] for pair in votes]
    need(all(len(pair) == 1 for pair in selected), "canonical-display-order-missing-or-duplicate")
    first, second = (pair[0] for pair in selected)
    if first.entity is not None and second.entity is not None:
        if first.entity == second.entity:
            return "same_entity_both_decisive"
        return "followed_marked_anchor_both_decisive" if first.entity == 0 else "fully_reversed_both_decisive"
    if "abstention" in (first.disposition, second.disposition):
        return "at_least_one_abstention"
    return "other_nondecisive"


def slot_kind(item):
    if item.slot is not None:
        return f"chose_{'AB'[item.slot]}"
    return "abstention" if item.disposition == "abstention" else "other_nondecisive"


def new_scope():
    return {"families": 0, "anchor_by_view_pair": {key: Counter(dict.fromkeys(ANCHOR_KINDS, 0)) for key in ("pooled", "anchor_0", "anchor_1")},
            "family_anchor_tracking": Counter(dict.fromkeys(FAMILY_KINDS, 0)),
            "matched_display_order_anchor_tracking": {key: Counter(dict.fromkeys(ORDER_KINDS, 0))
                                                       for key in ("entity_0_first", "entity_1_first", "pooled")},
            "chosen_display_slots": {key: Counter(dict.fromkeys(SLOT_KINDS, 0))
                                     for key in ("initial_mirror_0", "reversed_mirror_1", "pooled")},
            "choice_then_quote_checks": Counter(dict.fromkeys(QUOTE_KINDS, 0))}


def tally_family(scope, all_votes):
    scope["families"] += 1
    stable = []
    for anchor, pair in enumerate(all_votes):
        label, entity = anchor_choice(*pair, anchor)
        stable.append(entity)
        for group in ("pooled", f"anchor_{anchor}"):
            scope["anchor_by_view_pair"][group][label] += 1
    scope["family_anchor_tracking"][family_kind(*stable)] += 1
    for shown_first in (0, 1):
        category = same_display_order(all_votes, shown_first)
        scope["matched_display_order_anchor_tracking"][f"entity_{shown_first}_first"][category] += 1
        scope["matched_display_order_anchor_tracking"]["pooled"][category] += 1
    for views in all_votes:
        for mirror, item in enumerate(views):
            kind = slot_kind(item)
            scope["chosen_display_slots"]["initial_mirror_0" if mirror == 0 else "reversed_mirror_1"][kind] += 1
            scope["chosen_display_slots"]["pooled"][kind] += 1
    flat = [item for pair in all_votes for item in pair]
    Q = scope["choice_then_quote_checks"]
    Q["choice_correct_views"] += sum(view.correct for view in flat)
    Q["correct_choice_with_valid_trigger"] += sum(view.correct and view.trigger_valid for view in flat)
    Q["correct_choice_with_valid_entity"] += sum(view.correct and view.entity_valid for view in flat)
    Q["correct_choice_with_both_valid_quotes"] += sum(view.witness_valid for view in flat)
    Q["choice_correct_all_four_families"] += all(view.correct for view in flat)
    Q["quote_complete_families"] += all(view.witness_valid for view in flat)


def finalise_scope(scope, original):
    count = scope["families"]
    anchors, tracking = scope["anchor_by_view_pair"], scope["family_anchor_tracking"]
    aligned, slots = scope["matched_display_order_anchor_tracking"], scope["chosen_display_slots"]
    quotes = scope["choice_then_quote_checks"]
    need(sum(anchors["pooled"].values()) == 2 * count and all(sum(anchors[label].values()) == count for label in ("anchor_0", "anchor_1"))
         and sum(tracking.values()) == count and sum(aligned["pooled"].values()) == 2 * count
         and all(sum(aligned[label].values()) == count for label in ("entity_0_first", "entity_1_first"))
         and sum(slots["pooled"].values()) == 4 * count
         and all(sum(slots[label].values()) == 2 * count for label in ("initial_mirror_0", "reversed_mirror_1")),
         "descriptive-roster-conservation")
    need(count == original["families"] and 4 * count == original["views"]
         and quotes["choice_correct_views"] == original["correct_option_views"]
         and quotes["choice_correct_all_four_families"] == original["all_option_views_correct_families"]
         and quotes["correct_choice_with_both_valid_quotes"] == original["strict_witness_views"]
         and quotes["quote_complete_families"] == original["strict_witness_families"]
         and slots["pooled"]["abstention"] == original.get("disposition_abstention", 0)
         and tracking["followed_marked_anchor_both_stable"] == quotes["choice_correct_all_four_families"],
         "choice-or-witness-count-differs-from-registered-report")
    scope["distinct_stable_entity_families"] = tracking["followed_marked_anchor_both_stable"] + tracking["fully_reversed_both_stable"]
    scope["both_anchor_stable_families"] = count - tracking["one_or_both_anchors_unstable"]
    scope["different_decisive_entities_by_matched_order"] = {
        label: tally["followed_marked_anchor_both_decisive"] + tally["fully_reversed_both_decisive"] for label, tally in aligned.items()}
    scope["choice_correct_views_lost_at_quote_check"] = quotes["choice_correct_views"] - quotes["correct_choice_with_both_valid_quotes"]
    scope["choice_correct_families_lost_at_quote_check"] = quotes["choice_correct_all_four_families"] - quotes["quote_complete_families"]
    return scope


def analyse(grader, cases, tapes, official):
    replay = grader.summarise(cases, tapes)
    need(all(replay[key] == official[key] for key in ("reviewers", "strict_witness_family_overlap", "decision")),
         "original-witness-report-does-not-reproduce")
    output = {}
    for name in grader.common.REVIEWERS:
        groups = {scope: new_scope() for scope in SCOPES}
        for case, views in cases:
            all_votes = []
            for anchor in (0, 1):
                rows = []
                for mirror in (0, 1):
                    row, expected = views[(name, anchor, mirror)]
                    rows.append(vote(grader, case, anchor, row, expected, tapes[name][row["request_id"]]))
                all_votes.append(rows)
            for scope in ("total", "hard" if case["hard_geometry"] else "other"):
                tally_family(groups[scope], all_votes)
        need(groups["total"]["families"] == 24 and groups["hard"]["families"] == groups["other"]["families"] == 12,
             "registered-stratum-denominators-changed")
        output[name] = {scope: finalise_scope(rows, official["reviewers"][name][scope]) for scope, rows in groups.items()}
    return output


def audit(grader, packet_root, manifest_path, manifest_sha, review_dirs, review_shas, official_path, official_sha):
    common = grader.common
    manifest, wires = grader.admit_packet(packet_root, manifest_path, manifest_sha)
    receipts = {name: grader.review_receipt(name, review_dirs[name], review_shas[name], manifest["reviewer_wire_sha256"][name])
                for name in common.REVIEWERS}
    tapes = {name: grader.read_predictions(name, review_dirs[name], receipts[name], wires[name]) for name in common.REVIEWERS}
    official = common.parse(common.read_private(official_path, official_sha))
    need(official["study"] == "kam-maven-clause-witness-aggregate-v1" and official["protocol_sha256"] == common.PROTOCOL
         and official["packet_manifest_sha256"] == manifest_sha and official["reviewer_receipts_sha256"] == review_shas
         and official["cases"] == 24 and official["decision"]["pass"] is False,
         "official-witness-decision-or-matched-authority-differs")
    # The original owner grade and all blinded reviewer tapes authenticate before the owner key opens.
    owner = common.parse(common.read_private(packet_root / "scorer" / "key.private.json", manifest["owner_key_sha256"]))
    cases = grader.assemble_cases(owner, manifest, wires)
    return {"study": STUDY, "scope": "descriptive option analysis on exactly the sealed witness-review panel",
            "protocol_sha256": common.PROTOCOL, "packet_manifest_sha256": manifest_sha,
            "reviewer_receipts_sha256": review_shas, "official_witness_aggregate_sha256": official_sha,
            "audit_program_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "registered_source_files_sha256": PINS,
            "strict_witness_gate_passed": official["decision"]["pass"], "reviewers": analyse(grader, cases, tapes, official),
            "quote_comparison": "same responses graded for option choice alone and for quote-complete witnessed choice",
            "initial_slot_scope": "mirror zero in the owner pairing; separate from sorted request processing order"}


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("program", "packet-root", "manifest", "llama-review", "smol-review", "official-aggregate", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("manifest-sha256", "llama-safe-sha256", "smol-safe-sha256", "official-aggregate-sha256"):
        parser.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    try:
        need(not args.output.exists(), "fresh-audit-output-required")
        grader = load_registered_grader(args.program)
        dirs, pins = ({"llama": args.llama_review, "smol": args.smol_review},
                      {"llama": args.llama_safe_sha256, "smol": args.smol_safe_sha256})
        result = audit(grader, args.packet_root, args.manifest, args.manifest_sha256, dirs, pins,
                       args.official_aggregate, args.official_aggregate_sha256)
        print(grader.common.write_private(args.output, result))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as failure:
        msg = str(failure)
        safe = msg if type(failure) is ValueError and msg and all(c in "abcdefghijklmnopqrstuvwxyz-0123456789" for c in msg) else "option-audit-technical-stop"
        raise SystemExit(safe) from None


if __name__ == "__main__":
    main()

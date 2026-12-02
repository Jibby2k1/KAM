"""Count-only audit of an already authorized and decoded ContractNLI dev member."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from projector import EXPECTED, candidate_pairs, groups, input_member, read_role
from scope import (EXPANDED_LIMIT, TRAIN_CATALOG_PIN, TRAIN_PIN, bounded_read, digest, exclusive_write,
                   json_bytes, parse_json, reject_unless)

V2_BRIDGE_SHA = "b9ec3dd5f4ca9ec411ca1a8365451a2407e10cd8ea4436a830becacf789f1f1c"
GOLD = ("Entailment", "Contradiction")


def suspect_matches(doc):
    empty = {i for i, (a, b) in enumerate(doc.spans) if not doc.text[a:b].strip()}
    return empty, [(template, choice, len(ordinals), len(empty.intersection(ordinals)))
                   for template, (choice, ordinals) in doc.gold.items()
                   if empty.intersection(ordinals)]


def count(raw_train, raw_dev):
    wording, train = read_role(raw_train, "train")
    wording_dev, dev = read_role(raw_dev, "dev")
    reject_unless(digest(json_bytes(wording)) == TRAIN_CATALOG_PIN
                  and wording == wording_dev, "captured_dev_catalog")
    all_docs = train + dev
    reject_unless(len({d.native_id for d in all_docs}) == len(all_docs), "cross_role_author_id")
    components, _, links = groups(all_docs)
    reject_unless(groups(all_docs, independent=True)[0] == components, "independent_dev_groups")
    by_doc = {d.native_id: suspect_matches(d) for d in dev}
    tainted = {i for i, (_, matches) in by_doc.items() if matches}
    gold_rows = Counter()
    gold_refs = Counter()
    affected = Counter()
    affected_refs = Counter()
    template_groups = {choice: set() for choice in GOLD}
    original_arity = Counter()
    remainder_diagnostic = Counter()
    by_status_before = {choice: Counter() for choice in GOLD}
    by_status_after = {choice: Counter() for choice in GOLD}
    for doc in dev:
        for _, (choice, ordinals) in doc.gold.items():
            if choice in GOLD:
                gold_rows[choice] += 1
                gold_refs[choice] += len(ordinals)
        _, matches = by_doc[doc.native_id]
        for template, choice, arity, whitespace_hits in matches:
            affected[choice] += 1
            affected_refs[choice] += whitespace_hits
            template_groups[choice].add(template)
            original_arity[arity] += 1
            remainder_diagnostic[arity-whitespace_hits] += 1
            by_status_before[choice][arity] += 1
            by_status_after[choice][arity-whitespace_hits] += 1

    affected_components = dev_docs_quarantine = affected_components_touching_train = 0
    components_dev_only_with_twin = clean_components_dev_only_with_twin = 0
    affected_gold_lexical_pool_size = affected_gold_all_before = affected_docs_all_gold_refs = 0
    quarantined_all_gold = Counter()
    quarantined_all_gold_references = Counter()
    for i, component in enumerate(components):
        dev_docs = [all_docs[idx] for idx in component if all_docs[idx].role == "dev"]
        if not dev_docs:
            continue
        train_touch = any(all_docs[idx].role == "train" for idx in component)
        twin = any(candidate_pairs(d) for d in dev_docs)
        flagged = any(d.native_id in tainted for d in dev_docs)
        if flagged:
            affected_components += 1
            affected_components_touching_train += train_touch
            dev_docs_quarantine += len(dev_docs)
            for d in dev_docs:
                for _, (choice, gold) in d.gold.items():
                    if choice in GOLD:
                        quarantined_all_gold[choice] += 1
                        quarantined_all_gold_references[choice] += len(gold)
        if not train_touch and twin:
            components_dev_only_with_twin += 1
            clean_components_dev_only_with_twin += not flagged

    for doc in dev:
        if doc.native_id in tainted:
            affected_gold_lexical_pool_size += len(doc.spans)
            affected_gold_all_before += sum(choice in GOLD for choice, _ in doc.gold.values())
            affected_docs_all_gold_refs += sum(len(rows) for choice, rows in doc.gold.values() if choice in GOLD)
    return {
        "purpose": "count_only; no native outputs or model metrics",
        "source_bridged_decoded_dev_sha256": digest(raw_dev),
        "source_train_sha256": digest(raw_train),
        "author_dev_documents": len(dev), "author_dev_annotations": len(dev)*len(wording),
        "author_dev_inventory_spans": sum(len(d.spans) for d in dev),
        "whitespace_only_candidate_spans": sum(len(v[0]) for v in by_doc.values()),
        "whitespace_only_candidate_documents": sum(bool(v[0]) for v in by_doc.values()),
        "gold_rows": dict(gold_rows), "gold_references": dict(gold_refs),
        "affected_positive_hypothesis_status_rows": sum(affected.values()),
        "affected_positive_rows_by_status": {k: affected[k] for k in GOLD},
        "affected_whitespace_gold_references": sum(affected_refs.values()),
        "affected_whitespace_gold_references_by_status": {k: affected_refs[k] for k in GOLD},
        "distinct_affected_hypothesis_templates_count_only": len(set.union(*template_groups.values())),
        "distinct_affected_hypothesis_templates_by_status": {k: len(v) for k,v in template_groups.items()},
        "affected_documents": len(tainted),
        "affected_docs_total_inventory_spans": affected_gold_lexical_pool_size,
        "affected_docs_total_positive_rows": affected_gold_all_before,
        "affected_docs_total_gold_references": affected_docs_all_gold_refs,
        "affected_train_plus_dev_source_components": affected_components,
        "affected_components_touching_prior_train": affected_components_touching_train,
        "all_dev_docs_in_affected_components": dev_docs_quarantine,
        "all_positive_rows_in_quarantined_components_by_status": dict(quarantined_all_gold),
        "all_gold_references_in_quarantined_components_by_status": dict(quarantined_all_gold_references),
        "all_roles_source_component_count": len(components),
        "all_roles_source_links": links,
        "affected_gold_arity_unchanged_histogram": dict(original_arity),
        "counterfactual_nonblank_gold_arity_histogram_not_used_in_selection": dict(remainder_diagnostic),
        "affected_gold_arity_unchanged_by_status": {k: dict(v) for k,v in by_status_before.items()},
        "counterfactual_nonblank_gold_arity_by_status_not_used": {k: dict(v) for k,v in by_status_after.items()},
        "structurally_eligible_dev_only_components_before_blank_quarantine_pre_external_reservations":
            components_dev_only_with_twin,
        "structurally_eligible_dev_only_components_after_blank_quarantine_pre_external_reservations":
            clean_components_dev_only_with_twin,
        "no_dev_evidence_changed_or_written": True, "test_member_reads": 0,
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("train", "dev", "v2-bridge", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    args = p.parse_args()
    raw_train = bounded_read(args.train, EXPANDED_LIMIT, TRAIN_PIN)
    raw_dev, bridge_pin = input_member(args.dev, args.v2_bridge, V2_BRIDGE_SHA, "dev")
    reject_unless(bridge_pin == V2_BRIDGE_SHA, "v2_bridge_identity")
    exclusive_write(args.output, json_bytes(count(raw_train, raw_dev)))

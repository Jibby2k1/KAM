#!/usr/bin/env python3
"""Verify a DocRED source census publication without opening raw inputs."""

from hashlib import sha256
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent


def file(name, expected=None):
    blob = (BASE / name).read_bytes()
    if expected is not None and sha256(blob).hexdigest() != expected:
        raise ValueError("locked source file changed")
    return json.loads(blob) if name.endswith(".json") else None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    manifest = file("publication-manifest.json")
    pins = manifest["release_files_sha256"]
    for name, expected in pins.items():
        file(name, expected)
    protocol, report = file("protocol.json"), file("aggregate.json")
    for name, expected in file("execution-lock.json")["files"].items():
        require(pins[name] == expected, "execution lock changed")
    require(report["execution_lock_sha256"] == pins["execution-lock.json"] and report["training_documents"] == 3053
            and report["dev_test_and_distant_payloads_opened"] == 0 and report["no_model_scores"]
            and not report["revised_train_acquired"] and not report["semantic_witness_or_incomplete_label_review_done"],
            "training-only study scope changed")
    for key, prefix, leaf in (("source", "direct_train_bytes", "train_annotated.json.gz"),
                              ("relation_glossary", "direct_relations_bytes", "rel_info.json.gz")):
        row = report[key]
        source = protocol["source"]
        require(row["same_decompressed_bytes"] and row["same_parsed_source_order_and_values"]
                and row["author_bytes"] == source[prefix]
                and row["archive_bytes"] == source["hub_files"][leaf]["bytes"]
                and row["archive_sha256"] == source["hub_files"][leaf]["sha256"], "source crosscheck changed")
    require(report["payload_bytes"] == sum(report[k][n] for k in ("source", "relation_glossary")
                for n in ("author_bytes", "archive_bytes")) <= protocol["source"]["payload_total_ceiling_bytes"],
            "verified source budget changed")
    expected = {
        "kinship": (24, 25, 13, 27),
        "geographic_containment": (24, 47, 11, 23),
        "organization_control": (4, 5, 0, 0),
    }
    keys = ("constructible_global_pairs", "certified_family_upper_bound",
            "constructible_width_matched_global_pairs", "width_matched_family_upper_bound")
    require(set(report["families"]) == set(expected), "family list changed")
    for family, counts in expected.items():
        row = report["families"][family]
        spec = protocol["families"][family]
        props = row["properties"]
        require(tuple(row[k] for k in keys) == counts and row["same_endpoint_ner_type"] == spec["endpoint_type"]
                and set(props) == set(spec["relations"]) and row["at_least_four_disjoint_pairs"]
                and not row["certified_below_four_pairs"], "same-type family result changed")
        for r in props.values():
            normal, width = r["eligible_head_first_head_later"], r["eligible_equal_width_head_first_head_later"]
            require(r["publisher_metadata_present"] and r["criteria_counts"].get("primary_eligible", 0) == sum(normal)
                    and r["globally_disjoint_constructed_pairs"] <= r["per_property_upper_bound"] <= min(normal)
                    and r["width_matched_globally_disjoint_pairs"] <= r["width_matched_upper_bound"] <= min(width),
                    "relation-level capacity changed")
        require(sum(p["globally_disjoint_constructed_pairs"] for p in props.values()) == counts[0]
                and counts[0] <= counts[1] <= sum(p["per_property_upper_bound"] for p in props.values())
                and sum(p["width_matched_globally_disjoint_pairs"] for p in props.values()) == counts[2]
                and sum(p["width_matched_upper_bound"] for p in props.values()) == counts[3], "family capacity arithmetic changed")
    total = sum(counts[0] for counts in expected.values())
    null = report["head_only_position_null"]
    require(report["structural_capacity_gate"] and report["fewrel_comparator"]["training_rows"] == 44800
            and report["source_overview"]["entity_clusters_with_explicit_wikidata_id"] == 0
            and null == {"rows": 2 * total, "fixed_side_correct": total, "strict_pairs": total,
                         "fixed_side_strict_both_correct": 0}
            and report["endpoint_type_only_null"]["two_candidates_with_identical_type_in_every_row"] == 2 * total,
            "overlap scope or balanced null changed")
    print("Verified 52 matched source pairs, three fixed families, and a zero width-matched organization ceiling.")


if __name__ == "__main__":
    main()

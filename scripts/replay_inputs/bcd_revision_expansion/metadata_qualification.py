"""Compute a source-metadata component upper bound, before source-commit verification."""

from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import posixpath
from urllib.parse import urlsplit

from basic_qualification import (
    BROWSERS, EXPECTED_PLAN, NAMESPACES, PHASES, VERSION, compare_catalogs, owner, source_catalog,
)


class Components:
    def __init__(self):
        self.parents = {}
        self.links = {}

    def root(self, label):
        parent = self.parents.setdefault(label, label)
        if parent != label:
            parent = self.root(parent)
            self.parents[label] = parent
        return parent

    def union(self, a, b):
        left, right = sorted((self.root(a), self.root(b)))
        self.parents[right] = left

    def attach(self, label, attribute):
        self.union(label, self.links.setdefault(attribute, label))


def spec_document(link):
    parsed = urlsplit(link)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    host = parsed.hostname.lower()
    # Keep query parameters because some publishers use them to select a document.
    path = posixpath.normpath(parsed.path or "/").rstrip("/")
    return host, path, parsed.query


def attributes(compat):
    source = compat.get("source_file")
    if isinstance(source, str) and source:
        yield "file", posixpath.normpath(source)
    specs = compat.get("spec_url", [])
    if isinstance(specs, str):
        specs = [specs]
    for spec in specs:
        document = spec_document(spec)
        if document:
            yield "spec_document", document
    for tag in compat.get("tags", []):
        if isinstance(tag, str) and tag.startswith("web-features:"):
            yield "web_feature_tag", tag


def fold_catalog(data, components):
    todo = [(data[section], (section,)) for section in NAMESPACES if section in data]
    result = {}
    while todo:
        node, path = todo.pop()
        metadata = node.get("__compat")
        if isinstance(metadata, dict):
            label = owner((*path, "chrome"))
            components.root(label)
            for attribute in attributes(metadata):
                components.attach(label, attribute)
            for browser, entry in metadata.get("support", {}).items():
                if browser not in BROWSERS or not isinstance(entry, dict) or set(entry) != {"version_added"}:
                    continue
                added = entry["version_added"]
                if added is False or isinstance(added, str) and VERSION.fullmatch(added):
                    result[(*path, browser)] = added
        todo.extend((child, (*path, key)) for key, child in node.items()
                    if key != "__compat" and isinstance(child, dict))
    return result


def component_count(events, grouping):
    return len({grouping.root(owner(address)) for address in events})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    assert sha256(raw).hexdigest() == EXPECTED_PLAN
    plan = json.loads(raw)
    grouping = Components()
    eligible = {}
    for phase in PHASES:
        previous = None
        earliest = {}
        for source in plan["sources"][phase]:
            catalog, _ = source_catalog(args.archives, source)
            rows = fold_catalog(catalog, grouping)
            if previous is not None:
                for address, kind in compare_catalogs(previous, rows):
                    earliest.setdefault(address, (source["version"], kind))
            previous = rows
        eligible[phase] = earliest
    tallies = {}
    reserved = set()
    for phase in reversed(PHASES):
        candidates = eligible[phase]
        disjoint = {address: payload for address, payload in candidates.items()
                    if grouping.root(owner(address)) not in reserved}
        reserved.update(grouping.root(owner(address)) for address in disjoint)
        tallies[phase] = {
            "all_candidate_addresses": len(candidates),
            "metadata_components_before_exclusion": component_count(candidates, grouping),
            "metadata_components_after_exclusion": component_count(disjoint, grouping),
            "release_blocks_after_exclusion": len({release for release, _ in disjoint.values()}),
            "candidate_addresses_after_exclusion": len(disjoint),
        }
    limits = plan["stage_gates"]["minimum_components_after_coalescing_and_sham"]
    unconditional = {phase: tallies[phase]["metadata_components_before_exclusion"] >= minimum
                     for phase, minimum in limits.items()}
    candidate_release_count = len({release for release, _ in eligible["test"].values()})
    unconditional["test_release_blocks"] = candidate_release_count >= plan["stage_gates"]["minimum_test_publication_blocks"]
    receipt = {
        "protocol": "kam-ld06-bcd-revision-expansion-metadata-v1",
        "plan_sha256": EXPECTED_PLAN,
        "metadata_auditor_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "basic_auditor_sha256": sha256(Path(__file__).with_name("basic_qualification.py").read_bytes()).hexdigest(),
        "rules": "Union by namespace owner, normalized source file, canonical specification document, and web-features tag across all included published catalogs. Event commit unions and sham matching can further reduce within-cohort components.",
        "component_capacity": tallies,
        "metadata_join_attribute_counts": {
            name: sum(key[0] == name for key in grouping.links) for name in (
                "file", "spec_document", "web_feature_tag")
        },
        "unconditional_upper_bound_gates": unconditional,
        "stage": ("additional commit and sham checks required" if all(unconditional.values())
                  else "stop: component capacity misses before any split exclusion, commit unions or sham filtering"),
    }
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"counts": tallies, "unconditional_upper_bound_gates": unconditional}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

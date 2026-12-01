"""Independently count metadata join components using bipartite graph traversal."""

from collections import defaultdict, deque
from functools import lru_cache
from hashlib import sha256
import argparse
import json
from pathlib import Path
import posixpath
from urllib.parse import urlsplit

from basic_qualification import (
    EXPECTED_PLAN, NAMESPACES, PHASES, compare_catalogs, owner, scan_catalog, source_catalog,
)


@lru_cache(maxsize=None)
def upstream_link(url):
    parsed = urlsplit(url)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        document = posixpath.normpath(parsed.path or "/").rstrip("/")
        return parsed.hostname.lower(), document, parsed.query
    return None


def relations(compat):
    file = compat.get("source_file")
    if isinstance(file, str) and file:
        yield ("file", posixpath.normpath(file))
    direct = compat.get("spec_url", ())
    links = (direct,) if isinstance(direct, str) else direct
    for link in links:
        spec = upstream_link(link)
        if spec is not None:
            yield ("spec", spec)
    for tag in compat.get("tags", ()):
        if tag.startswith("web-features:"):
            yield ("tag", tag)


def node_rows(data, phase_relations):
    points = deque((data[section], (section,)) for section in NAMESPACES if section in data)
    while points:
        node, path = points.popleft()
        if "__compat" in node:
            phase_relations[path].update(relations(node["__compat"]))
        points.extend((child, (*path, key)) for key, child in node.items()
                      if key != "__compat" and type(child) is dict)


def invert(path_attributes, accepted):
    owner_to_attrs, attr_to_owners = defaultdict(set), defaultdict(set)
    for path in accepted:
        family = owner((*path, "chrome"))
        attributes = path_attributes[path]
        owner_to_attrs[family].update(attributes)
        for attribute in attributes:
            attr_to_owners[attribute].add(family)
    return owner_to_attrs, attr_to_owners


def components(path_attributes, accepted):
    owners_to_attrs, attrs_to_owners = invert(path_attributes, accepted)
    answer, visited_attributes = {}, set()
    for start in sorted(owners_to_attrs):
        if start in answer:
            continue
        answer[start] = start
        reachable = deque([start])
        while reachable:
            active = reachable.popleft()
            for attribute in owners_to_attrs[active].difference(visited_attributes):
                visited_attributes.add(attribute)
                linked_families = attrs_to_owners[attribute]
                for family in linked_families.difference(answer):
                    answer[family] = start
                    reachable.append(family)
    return answer


def tally(families, groups):
    counts = {}
    for phase in PHASES:
        rows = defaultdict(set)
        for family in families[phase]:
            rows[groups[family]].add(family)
        counts[phase] = {
            "components": len(rows),
            "largest_component_candidate_owners": max(map(len, rows.values()), default=0),
        }
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("first_audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    assert sha256(raw).hexdigest() == EXPECTED_PLAN
    plan = json.loads(raw)
    metadata_by_path = defaultdict(set)
    families, targets = {}, set()
    for phase in PHASES:
        targets_in_phase = set()
        previous = None
        for source in plan["sources"][phase]:
            catalog, _ = source_catalog(args.archives, source)
            node_rows(catalog, metadata_by_path)
            rows = scan_catalog(catalog)
            if previous is not None:
                targets_in_phase.update(address[:-1] for address, _ in compare_catalogs(previous, rows))
            previous = rows
        families[phase] = {owner((*path, "chrome")) for path in targets_in_phase}
        targets.update(targets_in_phase)
    all_scopes = {
        "all_scoped_metadata_paths": set(metadata_by_path),
        "paths_in_any_candidate_owner": {
            path for path in metadata_by_path if owner((*path, "chrome")) in set.union(*families.values())
        },
        "exact_candidate_paths_only": targets,
    }
    tallies = {
        scope: tally(families, components(metadata_by_path, paths))
        for scope, paths in all_scopes.items()
    }
    earlier_raw = args.first_audit.read_bytes()
    earlier = json.loads(earlier_raw)
    assert earlier["plan_sha256"] == EXPECTED_PLAN
    assert all(tallies["all_scoped_metadata_paths"][phase]["components"] ==
               earlier["component_capacity"][phase]["metadata_components_before_exclusion"] for phase in PHASES)
    receipt = {
        "protocol": "kam-ld06-bcd-revision-expansion-component-crosscheck-v1",
        "plan_sha256": EXPECTED_PLAN,
        "first_audit_sha256": sha256(earlier_raw).hexdigest(),
        "independent_graph_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "first_audit_component_counts_reproduced": True,
        "before_exclusion_counts_by_metadata_connector_scope": tallies,
    }
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(tallies, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

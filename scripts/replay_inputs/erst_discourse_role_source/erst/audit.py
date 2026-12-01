"""Compute count-only evidence for natural discourse role-pair feasibility."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import warnings
import xml.etree.ElementTree as ET

from fetch_pinned_train import LOCK, canonical, git_blob, read_roster, specification


def sha(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Candidate:
    geometry: str
    article: str
    genre: str
    relation: str
    role_first: bool
    marker: bool
    edu_pair: tuple


def nucleus(parent, nodes, children, definitions):
    """Read the one exact nucleus along native single-head span structure."""
    visited = set()
    while True:
        if parent in visited or parent not in nodes:
            raise ValueError("malformed source parent graph")
        visited.add(parent)
        current = nodes[parent]
        if current.tag == "segment":
            return parent
        if current.tag != "group" or current.get("type") != "span":
            return None
        support = children[parent]
        spans = [child for child in support if nodes[child].get("relname") == "span"]
        if len(spans) != 1 or any(
            child != spans[0] and definitions.get(nodes[child].get("relname")) != "rst" for child in support
        ):
            return None
        parent, = spans


def extract(raw, genre, mapping):
    xml = ET.fromstring(raw)
    definitions = {n.attrib["name"]: n.attrib["type"] for n in xml.findall("./header/relations/rel")}
    body = xml.find("./body")
    if xml.tag != "rst" or not definitions or body is None:
        raise ValueError("unrecognized native eRST XML format")
    nodes = {}
    children = defaultdict(list)
    segments = {}
    for item in body:
        if item.tag not in {"segment", "group"}:
            continue
        node = int(item.attrib["id"])
        if node in nodes or node < 1:
            raise ValueError("nonunique native source node")
        nodes[node] = item
        if item.get("parent") is not None:
            children[int(item.attrib["parent"])].append(node)
        if item.tag == "segment":
            segments[node] = norm("".join(item.itertext()))
    if not segments or list(segments) != sorted(segments):
        raise ValueError("native EDU list disagrees with source position IDs")
    if set(children) - nodes.keys():
        raise ValueError("orphan primary tree node")
    article = sha(list(segments.values()))
    marker_sources = set()
    for signal in xml.findall(".//signal"):
        source, tokens = signal.get("source", ""), signal.get("tokens", "")
        valid_tokens = re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", tokens)
        if signal.get("type") == "dm" and source.isdecimal() and valid_tokens:
            marker_sources.add(int(source))

    relation_map = {edge: (key, role) for key, options in mapping.items() for edge, role in options.items()}
    counts = Counter()
    observations = Counter()
    pairs = defaultdict(list)
    for sat, obj in nodes.items():
        edge = obj.get("relname")
        if edge not in relation_map:
            continue
        counts[f"primary_annotation:{edge}"] += 1
        name, chosen = relation_map[edge]
        if obj.tag != "segment":
            observations["satellite_is_not_one_native_EDU"] += 1
            continue
        parent = obj.get("parent")
        if parent is None or definitions.get(edge) != "rst":
            observations["missing_mono_nuclear_primary_parent"] += 1
            continue
        nuc = nucleus(int(parent), nodes, children, definitions)
        if nuc is None or nuc == sat:
            observations["nucleus_is_not_one_unambiguous_native_EDU"] += 1
            continue
        text1, text2 = segments[sat], segments[nuc]
        if not (text1 and text2) or text1 == text2:
            observations["empty_or_identical_normalized_EDU"] += 1
            continue
        left_role, right_role = (sat, nuc) if chosen == "satellite" else (nuc, sat)
        primary_marker = sat in marker_sources
        geo = sha(("kam-erst-discourse-role-source-v1", article, sat, nuc, edge))
        candidate = Candidate(geo, article, genre, name, left_role < right_role,
                              primary_marker, (sha(text1), sha(text2)))
        pairs[name, min(sat, nuc), max(sat, nuc)].append(candidate)
    accepted = []
    for duplicate in pairs.values():
        if len(duplicate) > 1:
            observations["repeated_or_conflicting_same_relation_span_pair"] += len(duplicate)
        else:
            accepted.extend(duplicate)
    if len(accepted) + sum(observations.values()) != sum(counts.values()):
        raise ArithmeticError("source role geometry counts do not reconcile")
    return accepted, article, counts, observations


def comparison_key(row, same_genre):
    return (row.relation, row.genre) if same_genre else (row.relation,)


def check_witness(rows, mapping, same_genre, min_pairs):
    def unique(items):
        items = list(items)
        return len(set(items)) == len(items)

    if (not unique(row.geometry for row in rows) or not unique(row.article for row in rows)
            or not unique(word for row in rows for word in row.edu_pair)):
        raise ArithmeticError("witness violated independent article or ordered EDU wording")
    cells = defaultdict(list)
    for row in rows:
        cells[comparison_key(row, same_genre), row.role_first].append(row.geometry)
    pairs = []
    count = Counter()
    for cell in sorted({key for key, _ in cells}):
        a, b = sorted(cells[cell, True]), sorted(cells[cell, False])
        if len(a) != len(b):
            raise ArithmeticError("native order is unbalanced within a registered relation slot")
        count[cell[0]] += len(a)
        pairs.extend(zip(a, b, strict=True))
    return {"validated_pairs": len(pairs), "distinct_articles": len(rows),
            "witness_pairs_by_family": {topic: count[topic] for topic in mapping},
            "witness_articles_by_genre": dict(Counter(row.genre for row in rows)),
            "witness_sha256": sha(pairs), "passes_registered_thresholds": all(count[topic] >= min_pairs for topic in mapping)}


def solve(rows, mapping, same_genre, min_pairs, maximize=False):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    available = {(comparison_key(row, same_genre), row.role_first) for row in rows}
    rows = sorted((row for row in rows if (comparison_key(row, same_genre), not row.role_first) in available),
                  key=lambda row: row.geometry)
    if not rows:
        verified = check_witness([], mapping, same_genre, min_pairs)
        verified["status"] = "no_opposite_order_candidates"
        return verified
    upper_by_article = defaultdict(list)
    upper_by_words = defaultdict(list)
    lower_by_family = defaultdict(list)
    balance = defaultdict(list)
    for index, row in enumerate(rows):
        upper_by_article[row.article].append((index, 1))
        for key in row.edu_pair:
            upper_by_words[key].append((index, 1))
        lower_by_family[row.relation].append((index, 1))
        balance[comparison_key(row, same_genre)].append((index, 1 if row.role_first else -1))
    sparse, ids, values, low, high = [], [], [], [], []

    def constraint(terms, lo, hi):
        for i, c in terms:
            sparse.append(len(low))
            ids.append(i)
            values.append(c)
        low.append(lo)
        high.append(hi)

    for index in (upper_by_article, upper_by_words):
        for terms in index.values():
            if len(terms) > 1:
                constraint(terms, 0, 1)
    for terms in balance.values():
        constraint(terms, 0, 0)
    if not maximize:
        for topic in mapping:
            constraint(lower_by_family[topic], 2 * min_pairs, np.inf)
    n = len(rows)
    direction = -1 if maximize else 1
    objective = direction + np.arange(n) / (n + 1) ** 2
    matrix = coo_matrix((values, (sparse, ids)), shape=(len(low), n)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
        fit = milp(objective, integrality=np.ones(n), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(matrix, low, high),
                   options={"time_limit": 15.0, "threads": 1, "mip_rel_gap": 0.0})
    chosen = []
    if fit.x is not None:
        if np.max(np.abs(fit.x - np.rint(fit.x))) > 1e-5:
            raise ArithmeticError("integer solver returned a fractional witness")
        chosen = [row for row, flag in zip(rows, fit.x, strict=True) if flag > 0.5]
    verified = check_witness(chosen, mapping, same_genre, min_pairs)
    verified["status"] = {0: "optimal", 1: "time_or_resource_limit", 2: "infeasible"}.get(fit.status, "indeterminate")
    if not maximize and fit.status == 0 and not verified["passes_registered_thresholds"]:
        raise ArithmeticError("integer gate result disagrees with witness readback")
    return verified


def row_counts(rows, mapping):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row.relation].append(row)
    output = {}
    for relation in mapping:
        relation_rows = buckets[relation]
        before = [row for row in relation_rows if row.role_first]
        after = [row for row in relation_rows if not row.role_first]
        docs_before = {row.article for row in before}
        docs_after = {row.article for row in after}
        output[relation] = {"role_first": len(before), "role_second": len(after),
                           "articles_role_first": len(docs_before), "articles_role_second": len(docs_after),
                           "loose_pair_upper_bound": min(len(docs_before), len(docs_after), len(docs_before | docs_after) // 2),
                           "rows_by_genre_and_order": {
                               genre: [sum(row.genre == genre for row in before), sum(row.genre == genre for row in after)]
                               for genre in sorted({row.genre for row in relation_rows})}}
    return output


def fixture():
    config = specification()
    mapping = config["semantic_relations"]
    source = b'''<rst><header><relations><rel name="causal-cause" type="rst"/>
    <rel name="causal-result" type="rst"/><rel name="contingency-condition" type="rst"/>
    <rel name="joint-list" type="multinuc"/></relations></header><body>
    <segment id="1" parent="6" relname="causal-cause">A follows C</segment>
    <segment id="2" parent="6" relname="span">This is T</segment>
    <segment id="3" parent="4" relname="causal-result">It started</segment>
    <segment id="4">Events</segment>
    <segment id="5" parent="7" relname="contingency-condition">A condition</segment>
    <group id="6" type="span" parent="7" relname="joint-list"/>
    <group id="7" type="multinuc"/><signals><signal source="1" type="dm" tokens="3,4"/></signals>
    </body></rst>'''
    rows, _, _, excluded = extract(source, "academic", mapping)
    assert len(rows) == 2 and len(excluded) == 1
    assert [(row.relation, row.role_first, row.marker) for row in rows] == [
        ("cause", True, True), ("cause", False, False)]
    assert solve(rows, {"cause": None}, True, 1)["status"] == "infeasible"
    row = rows[1]
    rows[1] = Candidate(row.geometry, "independent", "academic", row.relation, row.role_first, row.marker, row.edu_pair)
    assert solve(rows, {"cause": None}, True, 1)["passes_registered_thresholds"]


def run(private):
    import numpy
    import scipy

    config = specification()
    manifest, identity = read_roster(config["source"], private / "roster.json")
    mapping = config["semantic_relations"]
    all_rows, article_hashes = [], set()
    tags, discarded = Counter(), Counter()
    for entry in manifest["entries"]:
        path = private / "rs4" / Path(entry["path"]).name
        raw = path.read_bytes()
        if len(raw) != entry["bytes"] or git_blob(raw) != entry["git_blob"]:
            raise ValueError("input does not match fixed author-data roster")
        new_rows, article, counts, observations = extract(raw, entry["genre"], mapping)
        all_rows.extend(new_rows)
        article_hashes.add(article)
        tags.update(counts)
        discarded.update(observations)
    threshold = config["gates"]["per_family_pairs"]
    return {"protocol": config["protocol"], "protocol_sha256": LOCK,
            "source_metadata": config["source"], "private_roster_sha256": identity,
            "publisher_train_documents": manifest["publisher_train_documents"], "non_train_overlap": manifest["held_out_overlap"],
            "unique_document_fingerprints": len(article_hashes), "native_target_relation_counts": dict(tags),
            "discarded_geometry_counts": dict(discarded), "accepted_native_exact_EDU_edges": len(all_rows),
            "natural_semantic_orders": row_counts(all_rows, mapping),
            "natural_orders_with_attached_dm": row_counts([row for row in all_rows if row.marker], mapping),
            "natural_orders_without_attached_dm": row_counts([row for row in all_rows if not row.marker], mapping),
            "joint_same_genre_gate": solve(all_rows, mapping, True, threshold),
            "joint_pooled_genre_sensitivity": solve(all_rows, mapping, False, threshold),
            "same_genre_maximum_total_pair_capacity": solve(all_rows, mapping, True, threshold, maximize=True),
            "same_genre_family_exact_pair_capacity": {
                topic: solve([row for row in all_rows if row.relation == topic], {topic: mapping[topic]}, True,
                             threshold, maximize=True) for topic in mapping},
            "runtime": {"numpy": numpy.__version__, "scipy": scipy.__version__},
            "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--private", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        fixture()
        print("Generated native nucleus, semantic reversal, and article-isolation fixtures passed")
    else:
        if not args.private or not args.out:
            parser.error("expected committed input directory and aggregate-only output")
        out = run(args.private)
        with args.out.open("x") as file:
            file.write(json.dumps(out, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()

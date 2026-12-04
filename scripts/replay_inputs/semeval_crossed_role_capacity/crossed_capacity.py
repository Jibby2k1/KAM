"""Owner-only source census. Persist counts and witness commitment only."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import itertools
import json
import os
from pathlib import Path
import sys
import zipfile

import networkx as nx


HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "semeval_native_role_capacity"
sys.path.insert(0, str(LEGACY))
import capacity as prior


PROTOCOL_SHA = "69f31a127e638f6fbc29121e27ab50263de4db97b4689f78bebaf7cf843bb513"
PRIOR_SHA = "3676bb5d8c8591c27317f1571fab4b5ccd77cb415460b75456ee8576b2c8f6df"
OLD_ROSTER_SHA = "491ccf8b23f28f6f687e86c349294888b440274ab51265d32ed570181d2e38f3"
FEWREL_SHA = "336b5a9c81e21d47dd402732e9a6cafe4f00453a3e04f1ea99768c4e06d793bf"
FAMILIES = ("Cause-Effect", "Component-Whole")
SPLIT = "SemEval2010_task8_all_data/SemEval2010_task8_"
TRAIN = SPLIT + "training/TRAIN_FILE.TXT"
TEST_TEXT = SPLIT + "testing/TEST_FILE.txt"
TEST_KEY = SPLIT + "testing_keys/TEST_FILE_KEY.TXT"
TEST_DIRECTED = SPLIT + "testing_keys/TEST_FILE_FULL.TXT"
FAMILY_NAMES = {*prior.RELATIONS, "Other"}
SALT = b"kam-semeval-crossed-role-capacity-v1\0"


class CensusError(ValueError):
    """Source-safe exception whose message never includes source values."""


def require(condition, description):
    if not condition:
        raise CensusError(description)


def sha_file(path, expected):
    raw = path.read_bytes()
    require(prior.sha(raw) == expected, "Artifact pin mismatch")
    return raw


def lines(raw):
    try:
        return raw.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise CensusError("Invalid source encoding") from exc


def read_member(bundle, member, size):
    matches = [info for info in bundle.infolist() if info.filename == member]
    require(len(matches) == 1 and matches[0].file_size == size, "Archive member name or size mismatch")
    with bundle.open(matches[0]) as source:
        raw = source.read(size + 1)
    require(len(raw) == size, "Archive member body size mismatch")
    return raw


def parse_row(line):
    match = prior.ROW.fullmatch(line)
    require(match is not None, "Invalid tagged text framing")
    return int(match[1]), match[2]


def parse_annotation(label):
    if label == "Other":
        return label, ""
    typed = prior.LAB.fullmatch(label)
    require(typed is not None and typed[1] in prior.RELATIONS, "Invalid annotation grammar")
    return typed.groups()


def parse_annotated(raw, expected_ids):
    frame = lines(raw)
    require(len(frame) == 4 * len(expected_ids), "Invalid annotated member framing")
    tagged, labels = {}, {}
    for i, expected in enumerate(expected_ids):
        row, label, comment, empty = frame[4 * i:4 * (i + 1)]
        idx, sentence = parse_row(row)
        require(idx == expected and comment.startswith("Comment:") and not empty.strip(),
                "Invalid annotated record structure or ID sequence")
        tagged[idx] = sentence
        labels[idx] = parse_annotation(label)
    return tagged, labels


def parse_test_text(raw, expected_ids):
    frame = lines(raw)
    require(len(frame) == len(expected_ids), "Invalid unlabeled test frame size")
    tagged = {}
    for expected, line in zip(expected_ids, frame):
        idx, sentence = parse_row(line)
        require(idx == expected, "Unlabeled test ID sequence mismatch")
        tagged[idx] = sentence
    return tagged


def parse_test_key(raw, expected_ids):
    frame = lines(raw)
    require(len(frame) == len(expected_ids), "Invalid undirected key frame size")
    relation = {}
    for expected, line in zip(expected_ids, frame):
        fields = line.split("\t")
        require(len(fields) == 2 and fields[0] == str(expected) and fields[1] in FAMILY_NAMES,
                "Invalid undirected test key structure or ID sequence")
        relation[expected] = fields[1]
    return relation


def join_test(text, key, full, expected_ids):
    tagged = parse_test_text(text, expected_ids)
    family_key = parse_test_key(key, expected_ids)
    annotated_text, annotated_labels = parse_annotated(full, expected_ids)
    require(tagged == annotated_text, "Directed copy and clean test text disagree")
    require(family_key == {idx: value[0] for idx, value in annotated_labels.items()},
            "Directed copy and undirected official key disagree")
    return tagged, annotated_labels


def project_row(split, idx, sentence, annotation):
    span = prior.TAGS.fullmatch(sentence)
    tags = ("<e1>", "</e1>", "<e2>", "</e2>")
    require(span is not None and all(sentence.count(tag) == 1 for tag in tags),
            "Invalid exactly-once ordered marked spans")
    pre, first, between, second, post = span.groups()
    sides = prior.words(first), prior.words(second)
    require(all(sides), "Empty normalized marked nominal")
    distance = len(prior.words(between))
    band = 0 if distance <= 2 else 1 if distance <= 7 else 2
    bins = (*sorted(min(len(side), 2) for side in sides), band)
    masked = (*prior.words(pre), prior.PLACE, *prior.words(between), prior.PLACE, *prior.words(post))
    a, b = len(pre), len(pre) + len(first) + len(between)
    offsets = (a, a + len(first)), (b, b + len(second))
    return prior.Record((split, idx), *annotation, sides, prior.words("".join(span.groups())), masked, bins, offsets)


def rows_for(split, tagged, annotations):
    require(tagged.keys() == annotations.keys(), "Typed and literal source IDs disagree")
    return [project_row(split, idx, tagged[idx], annotations[idx]) for idx in sorted(tagged)]


def verify_old_selection(train, archived):
    require(prior.sha(train) == archived["source"]["train_sha256"], "Prior train proof fails source pin")
    records, _ = prior.decode(train)
    components, joins = prior.form_components(records)
    require(dict(joins) == archived["group_join_counts"], "Prior component topology did not replay")
    pure = {key: group for key, group in components.items() if len({r.relation for r in group}) == 1}
    selected = {family: prior.pair_relation(pure, family)[1] for family in prior.SCOUT_RELATIONS}
    seal = prior.check_witness(selected, records, components)
    require(seal == archived["private_selection_commitment_sha256"] == OLD_ROSTER_SHA,
            "Prior 96-row witness did not authenticate")
    old_ids = {idx for pairs in selected.values() for pair in pairs for idx in pair}
    require(len(old_ids) == 96, "Prior 96-row reservation did not replay")
    return old_ids


def independent_near(masked_rows):
    """Compare all possible intersections via a full multiset inverted index."""
    postings = defaultdict(list)
    sizes = []
    found = set()
    for i, tokens in enumerate(masked_rows):
        counts = Counter(zip(tokens, tokens[1:]))
        size = sum(counts.values())
        sizes.append(size)
        if size < 4:
            continue
        overlaps = defaultdict(int)
        for gram, count in counts.items():
            previous = postings[gram]
            for j, other_count in previous:
                other_size = sizes[j]
                if 10 * min(size, other_size) >= 9 * max(size, other_size):
                    overlaps[j] += min(count, other_count)
            previous.append((i, count))
        for j, intersection in overlaps.items():
            union = size + sizes[j] - intersection
            if 10 * intersection >= 9 * union:
                found.add((j, i))
    return found


def assign_components(groups):
    bins = {family: defaultdict(Counter) for family in FAMILIES}
    eligible = {family: {} for family in FAMILIES}
    group_counts = {family: defaultdict(Counter) for family in FAMILIES}
    for key, group in groups.items():
        roles = {(row.relation, row.direction) for row in group}
        contains_train = any(row.id[0] == "train" for row in group)
        relation_count = len({family for family, _ in roles})
        if contains_train:
            status = "connected_to_train"
        elif relation_count != 1:
            status = "held_mixed_relation"
        elif len(roles) != 1:
            status = "held_mixed_annotation_direction"
        else:
            status = "eligible"
        for family in FAMILIES:
            target = [row for row in group if row.id[0] == "test" and row.relation == family]
            if not target:
                continue
            bins[family][status].update(row.direction for row in target)
            group_counts[family][status].update({"components": 1})
            if status == "eligible":
                eligible[family][key] = target
    return eligible, bins, group_counts


def match_family(groups):
    index = defaultdict(lambda: defaultdict(list))
    directions = {key: records[0].direction for key, records in groups.items()}
    for key, records in groups.items():
        for row in records:
            index[row.bin][row.direction].append((key, row.id))
    choices = {}
    for per_role in index.values():
        for (left, a), (right, b) in itertools.product(per_role[prior.A], per_role[prior.B]):
            require(left != right, "An eligible source component has conflicting directions")
            item = prior.sha(SALT + prior.wire([a, b])), a, b
            edge = left, right
            if edge not in choices or item < choices[edge]:
                choices[edge] = item
    graph = nx.Graph()
    graph.add_nodes_from(sorted(groups))
    for rank, (edge, _) in enumerate(sorted(choices.items(), key=lambda pair: (pair[1], pair[0])), 1):
        graph.add_edge(*edge, weight=-rank)
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    selected = {(left, right) if directions[left] == prior.A else (right, left) for left, right in matching}
    pairs = sorted(choices[edge][1:] for edge in selected)
    return pairs, len(choices), selected


def independent_match_bound(groups, selected):
    # Build adjacency independently from component bin signatures. A vertex cover
    # of the same size as the witness matching provides an exact upper bound.
    signatures = {key: {row.bin for row in rows} for key, rows in groups.items()}
    neighbors = {
        a: [b for b, records in groups.items() if records[0].direction == prior.B and signatures[a] & signatures[b]]
        for a, rows in groups.items() if rows[0].direction == prior.A
    }
    left_partner = dict(selected)
    right_partner = {b: a for a, b in selected}
    require(len(left_partner) == len(right_partner) == len(selected) and
            all(b in neighbors[a] for a, b in selected), "Invalid matching witness on independent graph")
    reached_left = set(neighbors) - left_partner.keys()
    reached_right = set()
    pending = list(reached_left)
    while pending:
        a = pending.pop()
        for b in neighbors[a]:
            if left_partner.get(a) == b or b in reached_right:
                continue
            reached_right.add(b)
            require(b in right_partner, "Independent graph found an improving path")
            other = right_partner[b]
            if other not in reached_left:
                reached_left.add(other)
                pending.append(other)
    cover_left = set(neighbors) - reached_left
    require(all(a in cover_left or b in reached_right for a, adj in neighbors.items() for b in adj),
            "Independent vertex cover omits valid matching edge")
    bound = len(cover_left) + len(reached_right)
    require(bound == len(selected), "Independent matching upper bound disagrees")
    return bound, sum(map(len, neighbors.values()))


def verify_private_witness(groups, witness, rows):
    row_ids = [idx for pairs in witness.values() for pair in pairs for idx in pair]
    row_to_component = {row.id: key for key, group in groups.items() for row in group}
    by_id = {row.id: row for row in rows}
    require(all(idx[0] == "test" for idx in row_ids) and
            len(row_ids) == len({row_to_component[idx] for idx in row_ids}),
            "Combined witness repeats or imports a reserved source component")
    for family, pairs in witness.items():
        for left, right in pairs:
            a, b = by_id[left], by_id[right]
            require((a.relation, b.relation, a.direction, b.direction) == (family, family, prior.A, prior.B) and
                    a.bin == b.bin, "Private witness fails family, direction, or bin")
    return prior.sha(SALT + prior.wire(witness))


def infer_branch(ceilings):
    floor = min(ceilings.values())
    if floor < 12:
        return "close_source_below_12_per_type"
    if floor < 24:
        return "source_annotation_feasibility_only"
    if floor < 96:
        return "exploratory_ceiling_pending_review"
    return "confirmatory_size_possible_pending_semantic_review"


def summarize_rows(rows, old_reservation):
    groups, joins = prior.form_components(rows)
    masked = [row.masked for row in rows]
    independent = independent_near(masked)
    require(independent == set(prior.similar_pairs(masked)) and len(independent) == joins["masked_near"],
            "Independent full inverted multiset audit disagrees")
    eligible, counts, component_counts = assign_components(groups)
    ceilings, witness, report = {}, {}, {}
    statuses = ("connected_to_train", "held_mixed_relation", "held_mixed_annotation_direction", "eligible")
    for family in FAMILIES:
        family_groups = eligible[family]
        pairs, edge_count, matching = match_family(family_groups)
        ceiling, independent_edge_count = independent_match_bound(family_groups, matching)
        require(edge_count == independent_edge_count and ceiling == len(pairs), "Independent matching census disagrees")
        ceilings[family], witness[family] = ceiling, pairs
        report[family] = {
            "test_rows_by_direction": {role: sum(counts[family][s][role] for s in statuses) for role in (prior.A, prior.B)},
            "attrition": {
                status: {
                    "rows_by_direction": {role: counts[family][status][role] for role in (prior.A, prior.B)},
                    "components": component_counts[family][status]["components"],
                } for status in statuses
            },
            "eligible_components_by_direction": {
                role: sum(records[0].direction == role for records in family_groups.values()) for role in (prior.A, prior.B)
            },
            "matchable_component_edges": edge_count,
            "exact_maximum_pairs": ceiling,
            "independent_vertex_cover_bound": ceiling,
        }
    all_ids = {row.id for row in rows}
    require(all(("train", idx) in all_ids for idx in old_reservation), "Old roster omitted from global graph")
    mixed = [g for g in groups.values() if len({row.id[0] for row in g}) == 2]
    return {
        "coalesced_components": len(groups),
        "largest_component_rows": max(map(len, groups.values()), default=0),
        "train_test_components": len(mixed),
        "train_test_connected_held_rows": sum(row.id[0] == "test" for g in mixed for row in g),
        "group_join_counts": {**joins, "masked_near": len(independent)},
        "all_rows_near_multiset_crosscheck_exact": True,
        "families": report,
        "branch": infer_branch(ceilings),
        "witness_sha256": verify_private_witness(groups, witness, rows),
    }


def census(archive):
    sha_file(HERE / "PROTOCOL.md", PROTOCOL_SHA)
    archived = json.loads(sha_file(LEGACY / "aggregate.json", PRIOR_SHA))
    fewrel = HERE.parent / "fewrel_role_transfer" / "source-split-commitments.json"
    sha_file(fewrel, FEWREL_SHA)
    package = sha_file(archive, prior.ARCHIVE_SHA)
    require(len(package) == prior.ARCHIVE_BYTES, "Archive size pin mismatch")
    with zipfile.ZipFile(BytesIO(package)) as bundle:
        train = read_member(bundle, TRAIN, 1_397_759)
        test_text = read_member(bundle, TEST_TEXT, 349_638)
        test_key = read_member(bundle, TEST_KEY, 56_199)
        test_directed = read_member(bundle, TEST_DIRECTED, 473_888)

    old_reservation = verify_old_selection(train, archived)
    train_rows = rows_for("train", *parse_annotated(train, range(1, 8001)))
    test_rows = rows_for("test", *join_test(test_text, test_key, test_directed, range(8001, 10718)))
    require(len(train_rows) == 8000 and len(test_rows) == 2717, "Source roster size mismatch")
    result = summarize_rows(train_rows + test_rows, old_reservation)
    result.update({
        "study": "kam-semeval-crossed-role-capacity-v1",
        "scope": "official-source capacity before semantic review or model work",
        "protocol_sha256": PROTOCOL_SHA,
        "archive_sha256": prior.ARCHIVE_SHA,
        "archive_bytes": len(package),
        "source_member_sha256": {
            name: prior.sha(data) for name, data in
            ((TRAIN, train), (TEST_TEXT, test_text), (TEST_KEY, test_key), (TEST_DIRECTED, test_directed))
        },
        "directed_tagged_text_and_official_ids_exact": True,
        "directed_labels_stripped_to_official_undirected_key_exact": True,
        "old_capacity_sha256": PRIOR_SHA,
        "old_roster_commitment_sha256": OLD_ROSTER_SHA,
        "old_roster_reserved_rows": len(old_reservation),
        "train_rows": len(train_rows),
        "reserved_legacy_train_rows": sum(row.id[1] > 7109 for row in train_rows),
        "test_rows": len(test_rows),
        "non_target_train_bridge_rows": sum(row.relation not in FAMILIES for row in train_rows),
        "non_target_held_bridge_rows": sum(row.relation not in FAMILIES for row in test_rows),
        "same_relation_opposite_direction_components_excluded": True,
        "receipt_only_project_overlap": {
            "fewrel_role_transfer_commitment_sha256": FEWREL_SHA,
            "fewrel_exact_rows_joined": False,
            "note": "Published FewRel file-level commitments have no row projection in this census. Resolve any authorized project projections before a new model comparison.",
        },
        "original_document_ids_available": False,
        "encoder_pretraining_overlap_known": False,
        "semantic_review_performed": False,
        "model_scored": False,
        "networkx_version": nx.__version__,
        "code_sha256": {
            "crossed_capacity.py": prior.sha(Path(__file__).read_bytes()),
            "legacy/capacity.py": prior.sha((LEGACY / "capacity.py").read_bytes()),
        },
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        receipt = (json.dumps(census(args.archive), sort_keys=True, indent=2) + "\n").encode()
        fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as output:
            output.write(receipt)
    except CensusError as exc:
        parser.exit(1, f"Source census stopped: {exc}\n")
    print("Aggregate source-capacity receipt SHA-256", prior.sha(receipt))


if __name__ == "__main__":
    main()

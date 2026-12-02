"""E362 changed/stable donor eligibility and independent capacity checks."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import re

from contract_e370 import digest, encode, need
from shape_e370 import (candidates, fr_citations, other_prose_key, whole_body_number_count)


UNIT_CLASSES = ("amount", "percentage", "duration")


@dataclass(frozen=True)
class Record:
    role: str
    old: object
    new: object
    old_literal: object
    new_literal: object
    action: tuple | None
    all_other_prose_equal: bool
    exactly_one_number_whole_section: bool

    @property
    def key(self):
        return (*self.old.key, self.old_literal.marker, self.old_literal.literal_unit)

    @property
    def matching_features(self):
        literal = self.old_literal
        count = len(self.old.paragraphs)
        depth = literal.marker.count("(")
        length = len(literal.plain)
        headingless_len = len(literal.plain) - len(literal.marker)
        # The bin counts stripped prose after removing the printed label.
        if literal.marker:
            match = re.match(r"^(?:\([A-Za-z0-9]+\)\s*)+", literal.plain)
            headingless_len = len(literal.plain[match.end():].strip()) if match else length
        return (literal.literal_unit, depth, 1 if count == 1 else 2 if count <= 3 else 4,
                0 if headingless_len < 64 else 64 if headingless_len < 128 else 128 if headingless_len < 256 else 256,
                len(str(literal.value_hundredths)) - 3)


def rank(domain, key):
    return digest(domain.encode("ascii") + b" | " + encode(key))


def panel_index(sections):
    grouped = defaultdict(list)
    for section in sections:
        grouped[section.key].append(section)
    unique = {key: values[0] for key, values in grouped.items() if len(values) == 1}
    repetitions = sum(len(values) for values in grouped.values() if len(values) > 1)
    return unique, set(grouped) - set(unique), repetitions


def action_for(before, after):
    prior, prior_ambig = fr_citations(before.fields)
    later, later_ambig = fr_citations(after.fields)
    gained = later - prior
    if prior_ambig or later_ambig or len(gained) > 1:
        return None, "ambiguous_amendment_citation"
    if not gained:
        return None, "missing_new_section_citation"
    return next(iter(gained)), "unique_new_section_citation"


def candidates_for_block(old, new):
    rows_old, conflicts_old, repeats_old = panel_index(old)
    rows_new, conflicts_new, repeats_new = panel_index(new)
    counts = Counter({
        "earlier_repeated_typed_section_rows": repeats_old, "later_repeated_typed_section_rows": repeats_new,
        "earlier_unpaired_unique_typed_sections": len(rows_old.keys() - rows_new.keys()),
        "later_unpaired_unique_typed_sections": len(rows_new.keys() - rows_old.keys()),
    })
    earlier_locations = {record.locator for record in rows_old.values()}
    later_locations = {record.locator for record in rows_new.values()}
    counts["printed_section_location_present_in_both_but_key_changed"] = len(
        (earlier_locations & later_locations) -
        {rows_old[key].locator for key in rows_old.keys() & rows_new.keys()})
    output = []
    for key in sorted(rows_old.keys() & rows_new.keys()):
        before, after = rows_old[key], rows_new[key]
        if key in conflicts_old | conflicts_new:
            continue
        counts["exact_section_keys_in_both_editions"] += 1
        left, right = candidates(before), candidates(after)
        counts["eligible_earlier_paragraphs_in_paired_sections"] += len(left)
        counts["eligible_later_paragraphs_in_paired_sections"] += len(right)
        unchanged = before.shape == after.shape and before.plain == after.plain and before.fields == after.fields
        if unchanged:
            counts["whole_section_exact_stable_including_citation_fields"] += 1
        action, attribution = action_for(before, after)
        proposed = {"changed": [], "stable": []}
        for marker in sorted(left.keys() & right.keys()):
            a, b = left[marker], right[marker]
            if a.index != b.index:
                counts["shared_marker_moved_direct_P_position"] += 1
                continue
            if a.literal_unit != b.literal_unit or a.masked != b.masked:
                counts["eligible_both_but_other_leaf_material_differs"] += 1
                continue
            other_same = other_prose_key(before, a) == other_prose_key(after, b)
            count_one = whole_body_number_count(before, a) == whole_body_number_count(after, b) == 1
            if a.value_hundredths == b.value_hundredths:
                if unchanged and a.decimal == b.decimal:
                    counts["stable_eligible_leaves_before_section_dedup"] += 1
                    proposed["stable"].append(Record("stable", before, after, a, b, None, True, count_one))
                elif a.decimal != b.decimal:
                    counts["same_value_different_print_literal_never_stable"] += 1
                else:
                    counts["same_value_other_section_material_never_stable"] += 1
                continue
            counts["single_decimal_mechanically_changed_leaves_before_section_dedup"] += 1
            counts[attribution] += 1
            counts["mechanical_edits_all_other_prose_identical"] += int(other_same)
            counts["mechanical_edits_one_number_across_body"] += int(count_one)
            if action is not None:
                proposed["changed"].append(Record("changed", before, after, a, b, action, other_same, count_one))
        for role, choices in proposed.items():
            if choices:
                chosen = min(choices, key=lambda record: (rank("E362-role-v1", record.key), record.key))
                output.append(chosen)
                counts[f"kept_{role}_records_after_section_dedup"] += 1
                counts[f"discarded_{role}_same_section_alternates"] += len(choices) - 1
    return output, counts


class Families:
    def __init__(self, n):
        self.parents = list(range(n))

    def find(self, x):
        while self.parents[x] != x:
            x = self.parents[x]
        return x

    def connect(self, a, b):
        left, right = self.find(a), self.find(b)
        self.parents[max(left, right)] = min(left, right)


def family_ids(records, recent):
    universal = Families(len(records))
    seen = {}
    bases = Counter()
    for i, record in enumerate(records):
        old_template = (re.sub(r"^(?:\([A-Za-z0-9]+\)\s*)+", "", record.old_literal.before),
                        record.old_literal.after)
        keys = [("typed-section", record.old.key),
                ("subject-and-masked-leaf", record.old.subject, old_template)]
        # Detect whole masked-body duplicates independently of printed locators.
        def masked_body(section, literal):
            return tuple(("candidate", literal.masked) if slot == literal.index else ("other", body)
                         for slot, body in section.other_prose)
        keys += [("canonical-masked-body", masked_body(section, literal))
                 for section, literal in ((record.old, record.old_literal), (record.new, record.new_literal))]
        found = set()
        for section in (record.old, record.new):
            useful, _ = fr_citations(section.fields + section.ambient_fields)
            found |= {citation for citation in useful if citation[0] in recent}
        if record.action is not None:
            found.add(record.action)
        keys.extend(("printed-recent-FR", cite) for cite in sorted(found))
        for clue in keys:
            if clue in seen:
                if universal.find(i) != universal.find(seen[clue]):
                    bases[clue[0]] += 1
                universal.connect(i, seen[clue])
            else:
                seen[clue] = i
    return [universal.find(i) for i in range(len(records))], bases


def deterministic_graph(records, ids):
    by_features = defaultdict(list)
    for i, record in enumerate(records):
        if record.role == "stable":
            by_features[record.matching_features].append(i)
    edges = {}
    for i, record in enumerate(records):
        if record.role != "changed":
            continue
        for j in by_features.get(record.matching_features, ()):
            if ids[i] == ids[j] or record.old.key == records[j].old.key:
                continue
            pair = tuple(sorted((ids[i], ids[j])))
            key = (record.key, records[j].key)
            stamp = (rank("E362-match-v1", key), key)
            if pair not in edges or stamp < edges[pair][0]:
                edges[pair] = (stamp, i, j)
    return edges


def general_maximum_matching(vertices, edges):
    """Unweighted Edmonds alternating-forest contraction with stable graph order."""
    vertices = list(vertices)
    index = {value: i for i, value in enumerate(vertices)}
    graph = [[] for _ in vertices]
    for a, b in edges:
        x, y = index[a], index[b]
        graph[x].append(y)
        graph[y].append(x)
    n = len(graph)
    paired = [-1] * n

    def augment(root):
        father, seen, base = [-1] * n, [False] * n, list(range(n))
        seen[root] = True
        queue = deque([root])

        def common(a, b):
            ancestors = set()
            while True:
                a = base[a]
                ancestors.add(a)
                if paired[a] == -1:
                    break
                a = father[paired[a]]
            while base[b] not in ancestors:
                b = father[paired[base[b]]]
            return base[b]

        def trace(a, ancestor, attach, shrunk):
            while base[a] != ancestor:
                mate = paired[a]
                shrunk.update((base[a], base[mate]))
                father[a] = attach
                attach = mate
                a = father[mate]

        while queue:
            node = queue.popleft()
            for other in graph[node]:
                if base[node] == base[other] or paired[node] == other:
                    continue
                if other == root or (paired[other] != -1 and father[paired[other]] != -1):
                    ancestor = common(node, other)
                    shrunk = set()
                    trace(node, ancestor, other, shrunk)
                    trace(other, ancestor, node, shrunk)
                    for k in range(n):
                        if base[k] in shrunk:
                            base[k] = ancestor
                            if not seen[k]:
                                seen[k] = True
                                queue.append(k)
                elif father[other] == -1:
                    father[other] = node
                    if paired[other] == -1:
                        while other != -1:
                            enter = father[other]
                            step = paired[enter] if enter != -1 else -1
                            paired[other] = enter
                            if enter != -1:
                                paired[enter] = other
                            other = step
                        return
                    mate = paired[other]
                    seen[mate] = True
                    queue.append(mate)

    for r in range(n):
        if paired[r] == -1:
            augment(r)
    return [tuple(sorted((vertices[a], vertices[b]))) for a, b in enumerate(paired) if 0 <= b < a]


def verified_matching(records, ids):
    edges = deterministic_graph(records, ids)
    family_order = {}
    for i, f in enumerate(ids):
        item = (rank("E362-match-v1", records[i].key), records[i].key)
        family_order[f] = min(item, family_order.get(f, item))
    vertices = sorted(set(ids), key=family_order.__getitem__)
    graph = sorted(edges, key=lambda key: (edges[key][0], key))
    matched = general_maximum_matching(vertices, graph)

    import networkx as nx
    need(nx.__version__ == "3.6.1", "independent-matching-verifier-runtime-changed")
    independently = nx.Graph()
    independently.add_nodes_from(vertices)
    independently.add_edges_from(edges)
    maximum = len(nx.algorithms.matching.max_weight_matching(independently, maxcardinality=True))
    need(len(matched) == maximum and len({i for pair in matched for i in pair}) == 2 * maximum and
         all(pair in edges for pair in matched), "independent-max-capacity-disagrees")
    return [(records[edges[pair][1]], records[edges[pair][2]]) for pair in matched], len(edges), maximum


def bare_collisions(records):
    by = defaultdict(list)
    for section in records:
        for label, numeric in candidates(section).items():
            by[(section.section, label)].append((section.key, numeric.value_hundredths))
    return sum(len({key for key, _ in hits}) > 1 and len({value for _, value in hits}) > 1
               for hits in by.values())


def summarize_block(before, after, editions):
    records, counts = candidates_for_block(before, after)
    recent = {int(edition["revision"][:4]) - 1935 for edition in editions}
    ids, coalescence = family_ids(records, recent)
    matched, edges, capacity = verified_matching(records, ids)
    classes = Counter(target.old_literal.unit_class for target, _ in matched)
    changed_classes = Counter(x.old_literal.unit_class for x in records if x.role == "changed")
    stable_classes = Counter(x.old_literal.unit_class for x in records if x.role == "stable")
    counts["bare_key_collision_locations_earlier"] = bare_collisions(before)
    counts["bare_key_collision_locations_later"] = bare_collisions(after)
    counts["equal_body_no_edit_eligible_independent_of_matching"] = sum(x.role == "stable" for x in records)
    return {
        "candidate_counts": dict(sorted(counts.items())), "family_count": len(set(ids)),
        "coalescence_counts": dict(sorted(coalescence.items())), "opaque_eligible_family_edges": edges,
        "independent_maximum_capacity": capacity, "deterministic_matched_pairs": len(matched),
        "matched_classes": {key: classes[key] for key in UNIT_CLASSES},
        "action_qualified_changed_sections_by_class": {key: changed_classes[key] for key in UNIT_CLASSES},
        "eligible_stable_sections_by_class": {key: stable_classes[key] for key in UNIT_CLASSES},
        "matched_edits_all_other_prose_identical": sum(x.all_other_prose_equal for x, _ in matched),
        "matched_edits_one_number_throughout_body": sum(x.exactly_one_number_whole_section for x, _ in matched),
        "private_matching_commitment_sha256": digest(encode(sorted(
            (rank("E362-match-v1", (x.key, y.key)) for x, y in matched)))),
    }

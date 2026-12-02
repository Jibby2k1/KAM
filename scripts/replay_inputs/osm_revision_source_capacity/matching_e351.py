"""Exact source-only revision pairing, conservative families and general matching."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby, product
import json

from projection_e351 import CLASSES, Observation, SCALE

DOMAIN = b"kam-e344-osm-pair-v1\0"
TILE_STEP = SCALE // 4
MAX_COMPONENT_DISPLACEMENT = SCALE // 1000
LON_TILE_COUNT = 360 * 4
LAT_TILE_COUNT = 180 * 4
ALL_CLASSES = tuple(sorted(set(CLASSES.values())))
BIN_LABELS = ("1–3", "4–8", "9–15")


class MatchStop(Exception):
    pass


def need(ok, code):
    if not ok:
        raise MatchStop(code)


@dataclass(frozen=True)
class Occurrence:
    window: str
    sequence: int
    row: Observation


@dataclass(frozen=True)
class Pair:
    role: str
    earlier: Occurrence
    later: Occurrence

    @property
    def node(self):
        return self.earlier.row.node

    @property
    def stratum(self):
        gap = self.later.sequence - self.earlier.sequence
        band = 0 if gap <= 3 else 1 if gap <= 8 else 2
        return self.earlier.window, self.earlier.row.semantic_class, band

    @property
    def age(self):
        return self.later.sequence, self.later.row.edit_utc, self.later.row.version


@dataclass
class Candidate:
    node: int
    windows: set
    changesets: set
    locators: set
    selected: object


@dataclass(frozen=True)
class Edge:
    first: int
    second: int
    key: str
    changed: Pair
    stable: Pair

    @property
    def endpoints(self):
        return self.first, self.second


def tile(lat, lon):
    # Half-open fixed 0.25° intervals. Include physical maxima in the edge cells.
    return min((lat + 90 * SCALE) // TILE_STEP, LAT_TILE_COUNT - 1), min(
        (lon + 180 * SCALE) // TILE_STEP, LON_TILE_COUNT - 1)


def classify(before, after):
    a, b = before.row, after.row
    if b.version != a.version + 1:
        return "skipped_node_versions"
    if a.edit_utc == b.edit_utc:
        return "same_second_node_versions"
    if a.edit_utc > b.edit_utc:
        return "nonincreasing_edit_clock"
    if before.sequence == after.sequence:
        return "same_archive_file"
    if before.sequence > after.sequence:
        return "nonincreasing_archive_clock"
    if before.window != after.window:
        return "cross_window_endpoints"
    if a.exclusion or b.exclusion:
        return "ineligible_node_observation_endpoint"
    if a.semantic_class != b.semantic_class or a.name != b.name or a.ref != b.ref:
        return "changed_class_name_or_ref"
    if (a.lat, a.lon) == (b.lat, b.lon):
        return ("stable" if a.nonidentity_sha256 != b.nonidentity_sha256 else "stable_without_nonidentity_change")
    if a.tags_sha256 != b.tags_sha256:
        return "changed_coordinates_and_tags"
    if (max(abs(a.lat - b.lat), abs(a.lon - b.lon)) > MAX_COMPONENT_DISPLACEMENT
            or tile(a.lat, a.lon) != tile(b.lat, b.lon)):
        return "changed_outside_coordinate_guard"
    return "changed"


def candidates_from_ordered(observations):
    counters = Counter()
    candidates = {}
    last_node = 0
    for node, family in groupby(observations, key=lambda event: event.row.node):
        need(node > last_node, "projection_node_order_invalid")
        last_node = node
        counters["distinct_typed_nodes"] += 1
        copies = list(family)
        locators = {(event.row.semantic_class, event.row.name, *tile(event.row.lat, event.row.lon))
                    for event in copies if not event.row.exclusion}
        if not locators:
            # Still count observed version/copy/disappearance diagnostics below.
            counters["nodes_without_amenity_locator"] += 1
        known_changesets = {event.row.changeset for event in copies if event.row.changeset}
        clocks = {event.window for event in copies}
        unique, has_conflict = [], False
        for version, written in groupby(copies, key=lambda event: event.row.version):
            events = list(written)
            need(not unique or version > unique[-1].row.version, "projection_version_order_invalid")
            selected = min(events, key=lambda event: event.sequence)
            projections = {event.row for event in events}
            counters["identical_duplicate_occurrences"] += len(events) - len(projections)
            if len(projections) > 1:
                counters["conflicting_duplicate_versions"] += 1
                has_conflict = True
            unique.append(selected)
        counters["deduplicated_node_versions"] += len(unique)
        counters["deleted_node_versions"] += sum(e.row.action == "delete" for e in unique)
        ready = {}
        for before, after in zip(unique, unique[1:]):
            if before.row.action == "delete" and after.row.visible:
                counters["visible_reappearances_after_delete"] += 1
            role = classify(before, after)
            if role in ("stable", "changed") and not has_conflict:
                pair = Pair(role, before, after)
                if role not in ready or pair.age < ready[role].age:
                    ready[role] = pair
                counters["eligible_" + role + "_adjacent_pairs_before_family_reservations"] += 1
            else:
                counters[role if role not in ("stable", "changed") else "pair_on_conflicted_node"] += 1
        if not locators:
            continue
        if has_conflict:
            counters["conflicted_candidate_nodes"] += 1
        if len(ready) == 2:
            counters["dual_role_nodes_reserved_to_changed"] += 1
        selected_pair = ready.get("changed", ready.get("stable"))
        candidates[node] = Candidate(node, clocks, known_changesets, locators, selected_pair)
    return candidates, counters


class Components:
    def __init__(self, nodes):
        self.parents = {n: n for n in nodes}

    def find(self, n):
        while n != self.parents[n]:
            self.parents[n] = self.parents[self.parents[n]]
            n = self.parents[n]
        return n

    def link(self, a, b):
        u, v = self.find(a), self.find(b)
        if u != v:
            first, second = sorted((u, v))
            self.parents[second] = first


def families(candidates):
    components = Components(candidates)
    changeset_owner, tile_owner, names_by_tile = {}, {}, {}
    for node, candidate in sorted(candidates.items()):
        for change in sorted(candidate.changesets):
            components.link(node, changeset_owner.setdefault(change, node))
        for category, name, y, x in sorted(candidate.locators):
            components.link(node, tile_owner.setdefault((y, x), node))
            for dy, dx in product((-1, 0, 1), repeat=2):
                neighbor = (category, name, y + dy, (x + dx) % LON_TILE_COUNT)
                if neighbor in names_by_tile:
                    components.link(node, names_by_tile[neighbor])
            names_by_tile.setdefault((category, name, y, x), node)
    parent = {n: components.find(n) for n in candidates}
    windows = defaultdict(set)
    for node, group in parent.items():
        windows[group].update(candidates[node].windows)
    return parent, windows


def witness_digest(changed, stable):
    visible_ids = [(p.node, p.earlier.row.version, p.later.row.version) for p in (changed, stable)]
    return sha256(DOMAIN + json.dumps(visible_ids, separators=(",", ":")).encode()).hexdigest()


def edge_roster(candidates, parent, windows):
    options = defaultdict(lambda: {"changed": [], "stable": []})
    for node, candidate in sorted(candidates.items()):
        pair, group = candidate.selected, parent[node]
        if pair is not None and windows[group] == {pair.earlier.window}:
            options[pair.stratum][pair.role].append((group, pair))
    edges, stratum_counts = {}, {}
    for stratum, per_role in sorted(options.items()):
        local_families = {k: {g for g, _ in a} for k, a in per_role.items()}
        stratum_counts[stratum] = {
            "changed_family_options": len(local_families["changed"]),
            "stable_family_options": len(local_families["stable"]),
            "distinct_candidate_families": len(local_families["changed"] | local_families["stable"]),
        }
        for (g1, changed), (g2, stable) in product(per_role["changed"], per_role["stable"]):
            if g1 == g2:
                continue
            endpoints = tuple(sorted((g1, g2)))
            key = witness_digest(changed, stable)
            if endpoints not in edges or key < edges[endpoints].key:
                edges[endpoints] = Edge(*endpoints, key, changed, stable)
    ranked = sorted(edges.values(), key=lambda edge: edge.key)
    need(len({e.key for e in ranked}) == len(ranked), "duplicate_matching_hash")
    return ranked, stratum_counts


def edge_set(matching):
    return {tuple(sorted(edge)) for edge in matching}


def checked_networkx():
    try:
        import networkx as nx
    except ImportError:
        raise MatchStop("registered_networkx_exact_matching_version_required") from None
    need(nx.__version__ == "3.6.1", "registered_networkx_exact_matching_version_required")
    return nx


def exact_lex_matching(edges):
    """Maximum cardinality first, then earliest feasible hash-ranked edges."""
    nx = checked_networkx()

    def optimum(graph):
        return edge_set(nx.algorithms.matching.max_weight_matching(graph, maxcardinality=True))

    lookup = {e.endpoints: e for e in edges}
    graph = nx.Graph()
    graph.add_edges_from(lookup)
    selected = []
    goal = 0
    # Different connected components share no candidate family. Decompose to avoid
    # redoing unaffected blossom work for each hash-ordered feasibility trial.
    for block in nx.connected_components(graph):
        remaining = graph.subgraph(block).copy()
        available = optimum(remaining)
        target = len(available)
        goal += target
        block_edges = sorted((lookup[tuple(sorted(edge))] for edge in remaining.edges()), key=lambda edge: edge.key)
        for e in block_edges:
            if target == 0:
                break
            a, b = e.endpoints
            if not remaining.has_edge(a, b):
                continue
            if e.endpoints in available:
                feasible = available - {e.endpoints}
            else:
                feasible = optimum(remaining.subgraph(set(remaining) - {a, b}))
                if len(feasible) != target - 1:
                    remaining.remove_edge(a, b)
                    continue
            selected.append(e)
            remaining.remove_nodes_from((a, b))
            available = feasible
            target -= 1
        need(target == 0, "exact_matching_feasibility_trace_failed")
    need(len(selected) == goal, "matching_cardinality_mismatch")
    return sorted(selected, key=lambda edge: edge.key), goal


def independent_pair_guard(item, registered_members):
    """Recompute essential constraints without invoking production classify()."""
    a, b = item.earlier, item.later
    x, y = a.row, b.row
    if (a.window, a.sequence) not in registered_members or (b.window, b.sequence) not in registered_members:
        return False
    if not (a.window == b.window and 1 <= b.sequence - a.sequence <= 15
            and x.node == y.node and y.version - x.version == 1 and x.edit_utc < y.edit_utc
            and x.action == y.action == "modify" and x.visible and y.visible and not (x.exclusion or y.exclusion)
            and (x.semantic_class, x.name, x.ref) == (y.semantic_class, y.name, y.ref)
            and x.semantic_class in ALL_CLASSES and x.name
            and x.edit_utc <= registered_members[a.window, a.sequence]
            and y.edit_utc <= registered_members[b.window, b.sequence]):
        return False
    movement = tuple(abs(f - i) for i, f in zip((x.lat, x.lon), (y.lat, y.lon)))
    if item.role == "stable":
        return movement == (0, 0) and x.nonidentity_sha256 != y.nonidentity_sha256
    return (item.role == "changed" and any(movement) and all(d <= 10_000 for d in movement)
            and x.tags_sha256 == y.tags_sha256 and tile(x.lat, x.lon) == tile(y.lat, y.lon))


def verify_matches(selected, all_edges, parent, families_by_window, members, target):
    registered = {(m.window, m.sequence): m.state_timestamp for m in members}
    admitted = set(all_edges)
    consumed = set()
    previous = ""
    per_window = Counter()
    per_class = Counter()
    for edge in selected:
        changed, stable = edge.changed, edge.stable
        endpoint_set = {parent[changed.node], parent[stable.node]}
        need(edge in admitted and edge.key > previous and len(endpoint_set) == 2
             and endpoint_set == set(edge.endpoints) and not endpoint_set & consumed
             and changed.role == "changed" and stable.role == "stable"
             and changed.stratum == stable.stratum and edge.key == witness_digest(changed, stable)
             and all(families_by_window[g] == {changed.earlier.window} for g in endpoint_set)
             and independent_pair_guard(changed, registered) and independent_pair_guard(stable, registered),
             "independent_matching_witness_invalid")
        consumed |= endpoint_set
        previous = edge.key
        per_window[changed.earlier.window] += 1
        per_class[changed.earlier.row.semantic_class] += 1
    need(len(selected) == target and len(consumed) == 2 * target, "independent_matching_witness_count")
    return per_window, per_class


def qualify(observations, members, window_roles, *, witness=None):
    candidates, census = candidates_from_ordered(observations)
    parent, family_windows = families(candidates)
    edges, strata = edge_roster(candidates, parent, family_windows)
    matched, maximum = exact_lex_matching(edges)
    per_window, per_class = verify_matches(matched, edges, parent, family_windows, members, maximum)
    qualifying = {window for window, count in per_window.items() if count >= 2}
    arithmetic_bound = 0
    for name in window_roles:
        scoped = [v for k, v in strata.items() if k[0] == name]
        arithmetic_bound += min(sum(min(r["changed_family_options"], r["stable_family_options"])
                                    for r in scoped), sum(w == {name} for w in family_windows.values()) // 2)
    need(maximum <= arithmetic_bound, "matching_outside_certified_arithmetic_bound")
    gate = len(qualifying) >= 3 and len({window_roles[w] for w in qualifying}) >= 2
    if gate and witness is not None:
        witness(matched)
    return {
        "exact_maximum_disjoint_changed_stable_matches": maximum,
        "arithmetic_upper_bound_on_disjoint_matches": arithmetic_bound,
        "candidate_nodes": len(candidates), "candidate_families": len(family_windows),
        "observed_multiwindow_candidate_families_excluded": sum(len(w) > 1 for w in family_windows.values()),
        "family_edges_after_exact_pair_witness_collapse": len(edges),
        "matched_pairs_by_window": {w: per_window[w] for w in window_roles},
        "matched_pairs_by_class": {c: per_class[c] for c in ALL_CLASSES},
        "stratum_capacity": [
            {"window": w, "class": c, "sequence_gap_bin": BIN_LABELS[b], **raw}
            for (w, c, b), raw in sorted(strata.items())],
        "pair_and_duplicate_census": dict(census),
        "known_import_batch_relation_established": False,
        "candidate_nodes_with_no_recorded_changeset": sum(not c.changesets for c in candidates.values()),
        "window_and_role_gate_passed": gate,
        "both_clocks_in_independently_verified_matches": bool(matched),
        "independent_witness_edge_checks": len(matched),
    }

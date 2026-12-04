"""Pure conservative graph over independently authenticated source metadata."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import unicodedata


STUDY = "kam-wikisql-publisher-train-identity-graph-v1"
KINDS = ("table-id", "page-id", "page-title", "ordered-bank", "row-permuted-bank", "question")
SPACE = {"page-id": "enwiki", "page-title": "enwiki-e641", "ordered-bank": "e641-v1",
         "row-permuted-bank": "e641-v1", "question": "e641-v1"}
STATUS = frozenset(("complete", "partial", "unavailable"))
GAPS = frozenset(("alias_projection_partial", "expected_members_unknown", "historical_graph_unavailable",
                  "identity_namespace_unverified", "member_projection_partial", "metadata_only", "source_unavailable",
                  "test_questions_sealed", "unresolved_source_identity", "unlogged_exposure"))
SLUG = re.compile(r"[a-z][a-z0-9_.@-]{0,127}\Z", flags=re.ASCII)
SHA = re.compile(r"[a-f0-9]{64}\Z", flags=re.ASCII)


def require(condition, cause):
    if not condition:
        raise ValueError(cause)


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode()


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def is_slug(value):
    return type(value) is str and SLUG.fullmatch(value) is not None


def is_sha(value):
    return type(value) is str and SHA.fullmatch(value) is not None


def text_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@dataclass(frozen=True, order=True)
class Ref:
    publisher: str
    split: str
    table_id: str

    def __post_init__(self):
        require(is_slug(self.publisher) and is_slug(self.split) and type(self.table_id) is str
                and bool(self.table_id.strip()) and "\0" not in self.table_id, "invalid-source-table-ref")

    def wire(self):
        return [self.publisher, self.split, self.table_id]


@dataclass(frozen=True, order=True)
class Alias:
    kind: str
    namespace: str
    value: str

    def __post_init__(self):
        require(self.kind in KINDS and type(self.value) is str and bool(self.value.strip())
                and "\0" not in self.value, "invalid-typed-alias")
        require(is_slug(self.namespace) if self.kind == "table-id" else self.namespace == SPACE[self.kind],
                "alias-namespace-mismatch")
        if self.kind in {"ordered-bank", "row-permuted-bank"}:
            require(is_sha(self.value), "invalid-bank-digest")
        elif self.kind in {"page-title", "question"}:
            require(self.value == text_key(self.value) and (self.kind == "question" or "_" not in self.value),
                    "unnormalized-text-alias")
        elif self.kind == "page-id":
            require(self.value == self.value.strip() and self.value != "0", "invalid-e641-page-id")


def table_alias(ref):
    return Alias("table-id", ref.publisher, ref.table_id)


@dataclass(frozen=True)
class Row:
    ref: Ref
    aliases: frozenset[Alias]

    def __post_init__(self):
        require(isinstance(self.ref, Ref) and type(self.aliases) is frozenset
                and all(isinstance(item, Alias) for item in self.aliases), "invalid-projected-table-row")
        require({alias for alias in self.aliases if alias.kind == "table-id"} == {table_alias(self.ref)},
                "projected-table-id-disagrees-with-source-ref")


def identity_from_e641(e641, table, ref, questions=()):
    """Project an independently admitted E641 Table. Supply every authorized native question."""
    require(isinstance(table, e641.Table) and table.table_id == ref.table_id, "e641-table-identity-disagrees")
    aliases = {table_alias(ref)}
    for kind, value in table.aliases():
        require(kind in SPACE and kind != "question", "unexpected-e641-table-alias")
        aliases.add(Alias(kind, SPACE[kind], value))
    for raw in questions:
        require(type(raw) is str and bool(normalized := e641.text_key(raw)), "invalid-e641-source-question")
        aliases.add(Alias("question", SPACE["question"], normalized))
    return Row(ref, frozenset(aliases))


@dataclass(frozen=True)
class HistoricalComponent:
    authority_sha256: str
    members: tuple[Ref, ...]


@dataclass(frozen=True)
class Role:
    name: str
    status: str
    authority_sha256: tuple[str, ...]
    expected_members: int | None
    members: tuple[Ref, ...]
    identity_coverage: dict[str, str]
    gaps: frozenset[str] = frozenset()
    markers: frozenset[Alias] = frozenset()


class Components:
    def __init__(self, rows):
        self.parent = {ref: ref for ref in rows}

    def root(self, ref):
        while ref != self.parent[ref]:
            self.parent[ref] = self.parent[self.parent[ref]]
            ref = self.parent[ref]
        return ref

    def connect(self, first, second):
        a, b = sorted((self.root(first), self.root(second)))
        self.parent[b] = a


def indexed_rows(rows):
    by_ref = {}
    for row in rows:
        require(isinstance(row, Row) and row.ref not in by_ref, "duplicate-or-untyped-table-node")
        by_ref[row.ref] = row.aliases
    return by_ref


def has_full_table_keys(aliases):
    counts = Counter(alias.kind for alias in aliases)
    return (counts["ordered-bank"] == counts["row-permuted-bank"] == 1 and
            counts["page-id"] <= 1 and counts["page-title"] <= 1)


def admit_roles(roles, required_roles, historical):
    require(type(required_roles) is frozenset and required_roles and all(is_slug(role) for role in required_roles),
            "required-history-scope-not-declared")
    by_name = {}
    for role in roles:
        require(isinstance(role, Role) and is_slug(role.name) and role.name not in by_name and role.status in STATUS
                and type(role.identity_coverage) is dict and set(role.identity_coverage) == set(KINDS)
                and set(role.identity_coverage.values()) <= STATUS and type(role.gaps) is frozenset and role.gaps <= GAPS,
                "malformed-named-history-role")
        require(type(role.authority_sha256) is tuple and all(is_sha(pin) for pin in role.authority_sha256) and
                len(set(role.authority_sha256)) == len(role.authority_sha256), "invalid-role-authority")
        require(type(role.markers) is frozenset and all(isinstance(key, Alias) and
                role.identity_coverage[key.kind] != "unavailable" for key in role.markers), "invalid-role-alias-markers")
        require(type(role.members) is tuple and all(ref in historical for ref in role.members)
                and len(set(role.members)) == len(role.members), "unbound-or-duplicate-reserved-member")
        observed = len(role.members)
        expected = role.expected_members
        require(expected is None or (type(expected) is int and expected >= observed), "named-role-member-count-disagrees")
        coverage_values = set(role.identity_coverage.values())
        if role.status == "complete":
            require(bool(role.authority_sha256) and expected == observed and coverage_values == {"complete"}
                    and not role.gaps, "unresolved-role-cannot-be-complete")
        elif role.status == "partial":
            require(bool(role.authority_sha256) and bool(role.gaps) and bool(role.members or role.markers)
                    and coverage_values != {"unavailable"}, "mixed-history-needs-explicit-partial-coverage")
        else:
            require(not (role.members or role.markers) and bool(role.gaps) and coverage_values == {"unavailable"},
                    "unavailable-role-cannot-claim-covered-identity")
        by_name[role.name] = role
    require(set(by_name) == required_roles, "named-history-registry-coverage-disagrees")
    return by_name


def add_historical_components(graph, components, historical):
    by_authority = defaultdict(set)
    total = 0
    for group in components:
        require(isinstance(group, HistoricalComponent) and is_sha(group.authority_sha256)
                and type(group.members) is tuple and bool(group.members) and all(ref in historical for ref in group.members)
                and len(set(group.members)) == len(group.members), "invalid-historical-component-prior-membership")
        used = by_authority[group.authority_sha256]
        require(used.isdisjoint(group.members), "historical-authority-duplicate-component-membership")
        first, *other = group.members
        for ref in other:
            graph.connect(first, ref)
        used.update(group.members)
        total += 1
    return total, len(by_authority)


def pinned_lineage(lineage):
    require(type(lineage) is dict and len(lineage) >= 2 and all(is_slug(name) and name.endswith("sha256") and
            is_sha(value) for name, value in lineage.items()), "unbound-source-graph-input-pins")
    return dict(lineage)


@dataclass(frozen=True)
class GraphResult:
    safe: dict
    owner: dict
    component_by_current_ref: dict[Ref, str]
    reserved_components: frozenset[str]


def audit(current, historical, components, roles, *, required_roles, candidate_refs, lineage,
          development_role=None, test_roles=frozenset()):
    """Build all edges before evaluating any candidate or role. No rows are read here."""
    lineage = pinned_lineage(lineage)
    now, old = indexed_rows(current), indexed_rows(historical)
    require(bool(now) and type(candidate_refs) is frozenset and candidate_refs <= now.keys(),
            "invalid-or-unbound-current-candidate-set")
    require(len({(ref.publisher, ref.split) for ref in now}) == 1 and all(ref.split == "train" for ref in now),
            "current-wikisql-publisher-train-scope-disagrees")
    require(all(map(has_full_table_keys, now.values())), "current-complete-table-fingerprints-required")
    publisher = next(iter(now)).publisher
    require(all(keys == {table_alias(ref)} for ref, keys in old.items()
                if ref.publisher == publisher and ref.split == "test"),
            "official-test-history-requires-table-id-only-in-this-phase")
    for ref in now.keys() & old.keys():
        require(old[ref] <= now[ref], "same-immutable-table-ref-has-disagreeing-aliases")
    role_map = admit_roles(roles, required_roles, old)
    require(type(test_roles) is frozenset and test_roles <= role_map.keys() and development_role not in test_roles,
            "undeclared-test-history-role")
    for name, role in role_map.items():
        wiki_test_members = [ref for ref in role.members if ref.publisher == publisher and ref.split == "test"]
        require(not wiki_test_members or name in test_roles, "test-reservation-role-not-explicitly-scoped")
        if name in test_roles:
            require(len(wiki_test_members) == len(role.members) and not role.markers and
                    all(role.identity_coverage[kind] == "unavailable" for kind in SPACE),
                    "test-sidecar-cannot-claim-title-body-page-or-question-coverage")
    if development_role is not None:
        require(development_role in role_map and role_map[development_role].status == "complete"
                and bool(role_map[development_role].members) and set(role_map[development_role].members) ==
                {ref for ref in old if ref.publisher == publisher and ref.split == "dev"}
                and all(has_full_table_keys(old[ref]) for ref in role_map[development_role].members),
                "complete-development-role-required")
    rows = old | now
    graph = Components(rows)
    aliases = {}
    for ref, keys in rows.items():
        for key in keys:
            graph.connect(ref, aliases.setdefault(key, ref))
    historic_groups, historical_authorities = add_historical_components(graph, components, old)

    role_by_ref, role_by_alias = defaultdict(set), defaultdict(set)
    for name, role in role_map.items():
        for ref in role.members:
            role_by_ref[ref].add(name)
            for key in old[ref]:
                role_by_alias[key].add(name)
        for key in role.markers:
            role_by_alias[key].add(name)
    previous_roles = defaultdict(set)
    direct_by_ref = {}
    component_rows = defaultdict(list)
    for ref, keys in rows.items():
        root = graph.root(ref)
        component_rows[root].append(ref)
        direct = role_by_ref[ref].copy()
        for key in keys:
            direct.update(role_by_alias.get(key, ()))
        previous_roles[root].update(direct)
        if ref in now:
            direct_by_ref[ref] = frozenset(direct)

    current_roots = {graph.root(ref) for ref in now}
    owner_rows, map_current, reserved = [], {}, set()
    touched_by_role, candidates_by_status, current_by_status = Counter(), Counter(), Counter()
    eligible_groups = 0
    states = ("direct", "inherited_only", "no_named_key_match")
    for root in sorted(current_roots):
        owners = previous_roles[root]
        touched_by_role.update(owners)
        members = sorted(component_rows[root])
        current_members = [ref for ref in members if ref in now]
        candidates = [ref for ref in current_members if ref in candidate_refs]
        exact = [ref for ref in current_members if direct_by_ref[ref]]
        source_component = digest([STUDY, "component-identity", [ref.wire() for ref in members]])
        map_current.update(dict.fromkeys(current_members, source_component))
        if owners:
            reserved.add(source_component)
        for ref in current_members:
            status = "direct" if direct_by_ref[ref] else "inherited_only" if owners else "no_named_key_match"
            current_by_status[status] += 1
            if ref in candidate_refs:
                candidates_by_status[status] += 1
        eligible_groups += bool(candidates)
        owner_rows.append({"component": source_component, "current": [ref.wire() for ref in current_members],
                           "candidate_refs": [ref.wire() for ref in candidates], "direct_refs": [ref.wire() for ref in exact],
                           "known_reserved_roles": sorted(owners),
                           "disposition": "excluded_named_history" if owners else "retained_in_known_history_scope"})

    pending = [name for name, role in sorted(role_map.items()) if role.status != "complete"]
    history_scope = "named_history_only"
    if development_role is not None and test_roles:
        history_scope = "complete_development_and_available_test_membership"
        if all(role_map[name].status == "unavailable" for name in test_roles):
            history_scope = "development_only_conditional"
            if any(role.members or role.markers for name, role in role_map.items() if name != development_role):
                history_scope = "complete_development_and_other_known_history_without_test_membership"
    owner = {"study": f"{STUDY}-owner-refs", "lineage": lineage, "components": owner_rows,
             "role_or_evaluation_authorized": False}
    safe = {"study": STUDY, "lineage": lineage, "historical_scope": history_scope,
            "historical_status": "pending_evidence" if pending else "named_registry_matched",
            "pending_named_roles": pending, "role_or_evaluation_authorized": False,
            "unmatched_is_verified_global_independence": False,
            "current_physical_tables": len(now), "historical_physical_table_refs": len(old),
            "historical_components_replayed": historic_groups, "historical_component_authorities": historical_authorities,
            "current_components": len(current_roots), "candidate_table_refs": len(candidate_refs),
            "candidate_bearing_components": eligible_groups, "excluded_current_components": len(reserved),
            "retained_candidate_bearing_components": sum(bool(row["candidate_refs"]) and
                row["disposition"] == "retained_in_known_history_scope" for row in owner_rows),
            "current_ref_disposition": {state: current_by_status[state] for state in states},
            "candidate_ref_disposition": {state: candidates_by_status[state] for state in states},
            "roles": {name: {"status": role.status, "identity_coverage": role.identity_coverage,
                "authority_sha256": sorted(role.authority_sha256), "gaps": sorted(role.gaps),
                "expected_reserved_members": role.expected_members, "known_reserved_members": len(role.members),
                "distinct_typed_history_markers": len(role.markers), "current_components_matched": touched_by_role[name]}
                for name, role in sorted(role_map.items())}, "owner_refs_sha256": digest(owner)}
    return GraphResult(safe, owner, map_current, frozenset(reserved))

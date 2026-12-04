"""Conservative structural census for the pinned T-REx sample."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import unicodedata


STUDY = "kam-trex-original-sample-source-audit-v1"
HISTORY_STUDY = "kam-trex-named-history-projection-v1"
NORMALIZER = "kam-trex-identity-v1"
ROLES = ("nq", "hotpotqa", "2wiki", "quac", "maven", "wikisql", "wikidata")
NAMESPACES = ("entity_qid", "article_title", "body_exact", "evidence_sentence_exact")
COVERAGE = ("complete", "partial", "unavailable")
EXCLUDED_PIDS = {"P31", "P279", "P460"}
QID = re.compile(r"https?://www\.wikidata\.org/entity/(Q[1-9][0-9]{0,17})\Z", re.ASCII)
PID = re.compile(r"https?://www\.wikidata\.org/prop/direct/(P[1-9][0-9]{0,17})\Z", re.ASCII)
DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


class CensusStop(ValueError):
    """A categorical error suitable for an aggregate-only admission stop."""


def require(ok, reason):
    if not ok:
        raise CensusStop(reason)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8", "strict")


def is_digest(value):
    return type(value) is str and DIGEST.fullmatch(value) is not None


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def identity_key(namespace, value):
    """Owner projections share these exact canonical namespaces and normalizations."""
    require(namespace in NAMESPACES and type(value) is str, "identity_key_schema")
    if namespace == "entity_qid":
        require(re.fullmatch(r"Q[1-9][0-9]{0,17}", value, re.ASCII) is not None, "noncanonical_entity_qid")
    else:
        value = normalize(value.replace("_", " ") if namespace == "article_title" else value)
    require(bool(value), "empty_identity")
    return sha256(compact([NORMALIZER, namespace, value])).hexdigest()


def load_projection(role, source, pin):
    require(role in ROLES and is_digest(pin) and type(source) is dict
            and set(source) == {"study", "role", "normalizer", "authority_sha256", "namespaces"}
            and source["study"] == HISTORY_STUDY and source["normalizer"] == NORMALIZER
            and source["role"] == role and type(source["namespaces"]) is dict
            and set(source["namespaces"]) == set(NAMESPACES), "named_history_envelope")
    authority = source["authority_sha256"]
    require(type(authority) is list and 0 < len(authority) <= 128 and all(map(is_digest, authority))
            and authority == sorted(set(authority)), "named_history_authority")
    coverage, aliases = {}, {}
    for kind in NAMESPACES:
        field = source["namespaces"][kind]
        require(type(field) is dict and set(field) == {"status", "keys"} and field["status"] in COVERAGE
                and type(field["keys"]) is list and all(map(is_digest, field["keys"]))
                and field["keys"] == sorted(set(field["keys"]))
                and (field["status"] != "unavailable" or not field["keys"]), "named_history_namespace")
        coverage[kind] = {"status": field["status"], "identities": len(field["keys"])}
        aliases[kind] = set(field["keys"])
    return {"projection_sha256": pin, "authority_sha256": authority, "namespaces": coverage}, aliases


def _uri(value, pattern):
    require(value is None or type(value) is str, "nonscalar_native_uri")
    if not value:
        return None
    match = pattern.fullmatch(value)
    return match[1] if match else None


def _span(value, size):
    if (type(value) is list and len(value) == 2 and all(type(index) is int for index in value)
            and 0 <= value[0] < value[1] <= size):
        return tuple(value)
    return None


def _term(value, pattern, text):
    if value is None:
        return None, None, None
    require(type(value) is dict and {"uri", "boundaries", "surfaceform"} <= set(value), "native_triple_term_schema")
    identity = _uri(value["uri"], pattern)
    span, surface = _span(value["boundaries"], len(text)), value["surfaceform"]
    require(surface is None or type(surface) is str, "nonscalar_native_surface")
    if span is None or not surface or not normalize(surface) or text[span[0]:span[1]] != surface:
        return identity, None, None
    return identity, span, surface


@dataclass(frozen=True)
class Triple:
    doc: int
    subject: str | None
    predicate: str | None
    object: str | None
    sentence: int | None
    spans: tuple
    object_surface: str | None
    source_errors: tuple[str, ...]


def _triple(row, doc, text, sentences):
    require(type(row) is dict and {"sentence_id", "subject", "predicate", "object", "annotator"} <= set(row),
            "native_triple_schema")
    subject, span_s, _ = _term(row["subject"], QID, text)
    predicate, span_p, _ = _term(row["predicate"], PID, text)
    object_id, span_o, surface = _term(row["object"], QID, text)
    evidence = row["sentence_id"]
    sentence = evidence if type(evidence) is int and 0 <= evidence < len(sentences) and sentences[evidence] else None
    spans = (span_s, span_p, span_o)
    errors = []
    for label, condition in (("missing_direct_typed_identifier", not (subject and predicate and object_id)),
                             ("unnominated_spo_aligner", row["annotator"] != "SPOAligner"),
                             ("bad_sentence_reference", sentence is None),
                             ("missing_or_bad_exact_mention", None in spans),
                             ("coindexed_subject_and_object", subject is not None and subject == object_id)):
        if condition:
            errors.append(label)
    if None not in spans:
        first, second, third = sorted(spans)
        if first[1] > second[0] or second[1] > third[0]:
            errors.append("overlapping_mentions")
        if sentence is not None and not sentences[sentence][0] <= first[0] < third[1] <= sentences[sentence][1]:
            errors.append("mentions_outside_same_sentence")
    return Triple(doc, subject, predicate, object_id, sentence, spans, surface, tuple(errors))


class _Components:
    def __init__(self):
        self.parent = []
        self.rank = []

    def add(self):
        index = len(self.parent)
        self.parent.append(index)
        self.rank.append(0)
        return index

    def root(self, item):
        while item != self.parent[item]:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, left, right):
        a, b = self.root(left), self.root(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def _capacity(counts):
    """Each object contributes at most one member to each disjoint triad."""
    left, right = 0, sum(counts) // 3 + 1
    while right - left > 1:
        trial = (left + right) // 2
        if sum(min(count, trial) for count in counts) >= 3 * trial:
            left = trial
        else:
            right = trial
    return left


def _seen_relation_objects(triples):
    observed, certified_types = defaultdict(set), defaultdict(set)
    for triple in triples:
        if triple.subject and triple.predicate:
            # Unknown or nonentity objects also veto an observed singleton.
            observed[triple.subject, triple.predicate].add(triple.object)
        if triple.predicate == "P31" and not triple.source_errors:
            certified_types[triple.subject].add(triple.object)
    return observed, {item: next(iter(types)) for item, types in certified_types.items()
                      if len(types) == 1 and types == observed[item, "P31"]}


def _rank_candidate(triple, article, types):
    key = compact([article, triple.subject, triple.predicate, triple.object, types[triple.subject],
                   types[triple.object], triple.sentence, *triple.spans])
    return sha256(STUDY.encode() + b":root-candidate:" + key).digest(), key


def _safe_coverage(histories):
    return {role: histories[role][0] if role in histories else {
        "projection_sha256": None, "authority_sha256": [],
        "namespaces": {kind: {"status": "unavailable", "identities": 0} for kind in NAMESPACES}}
            for role in ROLES}


def census(documents, histories, *, legacy_bridge=None, document_count=10000, triad_min=24,
           predicate_min=2, per_predicate=8):
    """Assemble source closure and count one fixed candidate per unreserved root."""
    require(type(histories) is dict and set(histories) <= set(ROLES), "named_history_roster")
    groups, triple_rows, document_ids, previous = _Components(), [], [], {}
    historical = defaultdict(set)
    for role, (_, aliases) in histories.items():
        for namespace, keys in aliases.items():
            for key in keys:
                historical[namespace, key].add(role)
    direct_hits = defaultdict(set)
    for document in documents:
        ordinal = groups.add()
        require(ordinal < document_count and type(document) is dict
                and {"docid", "uri", "title", "text", "sentences_boundaries", "triples"} <= set(document),
                "native_document_schema_or_count")
        title, text = document["title"], document["text"]
        identity = _uri(document["docid"], QID)
        require(identity is not None and identity == _uri(document["uri"], QID)
                and type(title) is str and type(text) is str and normalize(title) and normalize(text), "native_article_identity")
        require(type(document["sentences_boundaries"]) is list and type(document["triples"]) is list,
                "native_sentence_or_triple_container")
        document_ids.append(identity)
        sentences = tuple(_span(item, len(text)) for item in document["sentences_boundaries"])
        triples = tuple(_triple(row, ordinal, text, sentences) for row in document["triples"])
        triple_rows.extend(triples)
        aliases = {("entity_qid", identity_key("entity_qid", identity)),
                   ("article_title", identity_key("article_title", title)), ("body_exact", identity_key("body_exact", text))}
        explicit_evidence = set()
        for triple in triples:
            # Auxiliary type statements are not provenance links to the carrier
            # of another fact that happens to mention the same payload entity.
            if not triple.predicate or triple.predicate in EXCLUDED_PIDS:
                continue
            if triple.subject:
                aliases.add(("entity_qid", identity_key("entity_qid", triple.subject)))
            if triple.sentence is not None:
                lo, hi = sentences[triple.sentence]
                evidence = text[lo:hi]
                if normalize(evidence):
                    explicit_evidence.add(evidence)
                    aliases.add(("evidence_sentence_exact", identity_key("evidence_sentence_exact", evidence)))
        for alias in aliases:
            groups.join(ordinal, previous.setdefault(alias, ordinal))
            direct_hits[ordinal].update((role, alias[0]) for role in historical.get(alias, ()))
        if legacy_bridge is not None:
            direct_hits[ordinal].update(legacy_bridge.match(title, text, explicit_evidence))
    require(len(document_ids) == document_count, "native_document_count")

    root_of = tuple(groups.root(index) for index in range(document_count))
    exposed = {root_of[index] for index, hits in direct_hits.items() if hits}
    seen_objects, types = _seen_relation_objects(triple_rows)
    first, overlapping, winners = Counter(), Counter(), {}
    complete_rows = 0
    for triple in triple_rows:
        root = root_of[triple.doc]
        additional = tuple(label for label, failed in (
            ("excluded_predicate", triple.predicate in EXCLUDED_PIDS),
            ("conflicting_or_unresolved_observed_objects", triple.subject is not None and triple.predicate is not None
             and len(seen_objects[triple.subject, triple.predicate]) != 1),
            ("missing_or_conflicting_explicit_type", triple.subject not in types or triple.object not in types),
            ("history_component", root in exposed),
        ) if failed)
        reasons = triple.source_errors + additional
        if reasons:
            first[reasons[0]] += 1
            overlapping.update(reasons)
            continue
        complete_rows += 1
        rank = _rank_candidate(triple, document_ids[triple.doc], types)
        if root not in winners or rank < winners[root][0]:
            winners[root] = rank, triple
    require(sum(first.values()) + complete_rows == len(triple_rows), "triple_denominator")

    buckets = defaultdict(list)
    for _, triple in winners.values():
        buckets[triple.predicate, types[triple.subject], types[triple.object]].append(triple)
    by_predicate, removed_display_collisions = Counter(), 0
    for (predicate, _, _), bucket in buckets.items():
        displays = defaultdict(set)
        for triple in bucket:
            displays[normalize(triple.object_surface)].add(triple.object)
        conflict = {value for objects in displays.values() if len(objects) > 1 for value in objects}
        counts = Counter(triple.object for triple in bucket if triple.object not in conflict)
        removed_display_collisions += len(bucket) - sum(counts.values())
        by_predicate[predicate] += _capacity(tuple(counts.values()))
    total = sum(by_predicate.values())
    coverage = _safe_coverage(histories)
    complete_history = all(detail["status"] == "complete" for item in coverage.values() for detail in item["namespaces"].values())
    passed = total >= triad_min and sum(value >= per_predicate for value in by_predicate.values()) >= predicate_min
    hits_by_role = {role: {kind: sum((role, kind) in hits for hits in direct_hits.values()) for kind in NAMESPACES}
                    for role in ROLES}
    return {"documents": document_count, "distinct_article_qids": len(set(document_ids)), "raw_triples": len(triple_rows),
            "source_components": len(set(root_of)), "direct_history_documents": sum(bool(hits) for hits in direct_hits.values()),
            "excluded_history_components": len(exposed), "excluded_history_documents": sum(root in exposed for root in root_of),
            "direct_history_by_role_and_namespace": hits_by_role, "named_history_coverage": coverage,
            "all_named_identity_projections_marked_complete": complete_history,
            "legacy_history_coverage": legacy_bridge.coverage() if legacy_bridge is not None else None, "first_exclusion_counts": dict(first),
            "overlapping_exclusion_counts": dict(overlapping), "candidate_rows_before_component_selection": complete_rows,
            "candidate_components": len(winners), "components_excluded_by_display_collision": removed_display_collisions,
            "typed_buckets_before_display_filter": len(buckets), "structural_triads_by_predicate": dict(by_predicate),
            "structural_triads_total": total, "structural_capacity_gate_passed": passed,
            "history_scope": "only_authenticated_named_typed_keys",
            "confirmation_role_exists": False, "semantic_review_run": False, "model_run": False,
            "outputs_contain_source_rows": False}

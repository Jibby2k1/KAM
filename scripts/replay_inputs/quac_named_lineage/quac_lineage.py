"""Typed, source-only QuAC lineage audit on an already frozen E515 partition."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import os

import census_maven as maven
from source_components import DIGEST, Key, article_keys, require


TIERS = {"repeat": ("empty", "nonempty"), "complete-prefix": ("adjacent", "intervening")}
REASON_BY_TYPE = {
    "wiki_page": "article_title", "legacy_title": "article_title",
    "body_exact": "section_body", "legacy_body_words": "section_body",
    "legacy_body_alnum": "section_body", "legacy_title_body_words": "section_body",
    "query_exact": "exact_question", "legacy_query_words": "exact_question",
    "legacy_query_alnum": "exact_question",
}
REASONS = ("article_title", "section_body", "exact_question", "registered_24_word_overlap")
HISTORICAL_NQ_SAFE = "46807215fad368efa05cb27ad4eb0ecfa25202a46ad53ab0dc5549619f56ad8f"
HISTORICAL_NQ_LEDGER = "15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b"
MAVEN_SAFE = "7edc56c58a4d0399239334aed7ae9164c2ff3235ae7a83fad96e15b12dba80b9"
MAVEN_LEDGER = "5ddc06412662125b79cba244b1ad3bfa63f8f9864cf1906e70ca904359f484d9"


@dataclass(frozen=True)
class Section:
    # Index in the input tuple is the original physical section ordinal.
    group: int
    title: str
    body: str
    questions: tuple[str, ...]


@dataclass(frozen=True)
class Candidate:
    tier: str
    priority: tuple[int, bytes]
    sections: tuple[int, int]
    turns: tuple[int, int] | None = None
    legacy_geometry: str | None = None


@dataclass(frozen=True)
class Audit:
    safe: dict
    retained: tuple[Candidate, ...]
    reasons_by_group: dict[int, frozenset[str]]


@dataclass
class History:
    typed: dict[Key, set[str]]
    maven_bank: dict[str, set[str]]

    @classmethod
    def create(cls, reservations, maven_bank):
        require(set(maven_bank) == set(maven.HISTORY_KINDS), "MAVEN identity namespaces differ")
        typed = defaultdict(set)
        for record in reservations:
            for key in record.keys:
                if key.namespace in REASON_BY_TYPE:
                    typed[key].add(record.role)
        return cls(dict(typed), maven_bank)

    def hits(self, section):
        hits = set()
        keys = set(article_keys(page=section.title, complete_body=section.body))
        for question in section.questions:
            keys.update(article_keys(question=question))
        for key in keys:
            hits.update((REASON_BY_TYPE[key.namespace], role) for role in self.typed.get(key, ()))
        if maven.text_digest(maven.normalize(section.title)) in self.maven_bank["title"]:
            hits.add(("article_title", "maven_history_union"))
        tokens = maven.words(section.body)
        if maven.text_digest(" ".join(tokens)) in self.maven_bank["body"]:
            hits.add(("section_body", "maven_history_union"))
        if any(word.hex() in self.maven_bank["passage"] for word in maven.ngrams(tokens, 24)):
            hits.add(("registered_24_word_overlap", "maven_history_union"))
        return hits


def signed_json(path, pin, maximum, *, private=False):
    require(type(pin) is str and DIGEST.fullmatch(pin) is not None, "invalid input hash")
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), "noncanonical input path")
    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        require(0 < stat.st_size <= maximum and (not private or stat.st_mode & 0o077 == 0),
                "input exceeds budget or private file has public permissions")
        payload = handle.read(maximum + 1)
    require(len(payload) == stat.st_size and sha256(payload).hexdigest() == pin, "source or ledger hash differs")
    return json.loads(payload)


def admit_history(*, nq_manifests, nq_safe_path, nq_ledger_path, maven_safe_path, maven_ledger_path):
    """Accept only the named previous receipts and their original owner-side projections."""
    from history_inventory import trusted_reservations
    from run_source_census import parse_extra

    nq_safe = signed_json(nq_safe_path, HISTORICAL_NQ_SAFE, 1_000_000)
    maven_safe = signed_json(maven_safe_path, MAVEN_SAFE, 1_000_000)
    require(nq_safe["history_ledger_sha256"] == HISTORICAL_NQ_LEDGER
            and maven_safe["owner_history_sha256"] == MAVEN_LEDGER, "history receipt does not bind its ledger")
    old_nq, _, nq_public_count = trusted_reservations(nq_manifests)
    require(nq_public_count == nq_safe["historical_nq"], "old NQ manifest replay differs")
    nq_records, nq_extra_counts = parse_extra(signed_json(nq_ledger_path, HISTORICAL_NQ_LEDGER,
                                                        30_000_000, private=True))
    require(nq_extra_counts == nq_safe["additional_known_history"], "typed NQ ledger replay differs")
    mav_data = signed_json(maven_ledger_path, MAVEN_LEDGER, 160_000_000, private=True)
    mav_bank, _ = maven.checked_history(mav_data)
    require(mav_data["coverage"] == maven_safe["coverage"] and
            {key: len(values) for key, values in mav_bank.items()} == maven_safe["union_fingerprints"],
            "MAVEN union replay differs")
    coverage = {"old_nq_safe_sha256": HISTORICAL_NQ_SAFE, "nq_typed_ledger_sha256": HISTORICAL_NQ_LEDGER,
                "maven_history_safe_sha256": MAVEN_SAFE, "maven_history_ledger_sha256": MAVEN_LEDGER,
                "old_nq_roster_replay": nq_public_count["unique_by_key"],
                "old_nq_body_projection": nq_extra_counts["named_sources"]["nq_source_visible_historical_articles"][
                    "distinct_by_key"]["body_exact"],
                "historical_title_spelling_and_revision_scope": "producer_normalized_strings_only",
                "nq_named_projection_status": {k: v["status"] for k, v in nq_extra_counts["named_sources"].items()},
                "nq_typed_projection_unavailable": nq_extra_counts["unavailable"],
                "maven_history_coverage": maven_safe["coverage"],
                "maven_history_union_sizes": maven_safe["union_fingerprints"],
                "additional_scope_limits": ["fresh_nq_16_engineering_and_96_confirmation_not_projected",
                    "old_nq_288_unrecovered_source_bodies", "cross_revision_aliases_unverified",
                    "only_registered_exact_substrings_and_source_roles", "backbone_pretraining_unobserved"]}
    return History.create((*old_nq, *nq_records), mav_bank), coverage


def from_complete_prefix(archive, native, old, preflight, expected_counts):
    """Recover just the winning section references using the unchanged parent tally."""
    sections = old.load_sections(archive)
    require(len(sections) == len(native), "QuAC source section roster drift")
    groups = old.make_groups(sections)
    tally, candidates = preflight.Tally(), {}
    projected = []
    for i, (body, dialogue) in enumerate(zip(sections, native, strict=True)):
        require(groups[i] == dialogue.group and body.article == dialogue.visible_title[0]
                and len(body.turns) == len(dialogue.endpoints), "QuAC source section binding differs")
        projected.append(Section(dialogue.group, body.article, body.body,
                                 tuple(endpoint.question for endpoint in dialogue.endpoints)))
        for first, second in combinations(dialogue.endpoints, 2):
            tier = "adjacent" if second.position == first.position + 1 else "intervening"
            require(first.dialogue == second.dialogue == i, "QuAC inherited section order differs")
            prefix = preflight.prefix(dialogue, first.position)
            prior = tally.selected.get(dialogue.group)
            tally.record(dialogue, first, prefix, dialogue, second, prefix, tier, old.normalized)
            current = tally.selected.get(dialogue.group)
            if current is not prior:
                candidates[dialogue.group] = Candidate(tier, current.priority, (i, i),
                                                       (first.position, second.position), current.legacy_geometry)
    require(tally.report(TIERS["complete-prefix"]) == expected_counts,
            "QuAC complete-prefix replay differs before lineage audit")
    return tuple(projected), tuple(candidates.values())


def audit(sections, candidates, history, *, phase="complete-prefix", expected_original=None):
    """Match on all source sections and exclude their fixed components without adjusting priorities."""
    require(phase in TIERS and len(sections) > 0, "unknown or empty QuAC lineage phase")
    tiers = TIERS[phase]
    require(all(isinstance(row, Section) and type(row.group) is int and 0 <= row.group < len(sections)
                and all(type(text) is str and text.strip() for text in (row.title, row.body))
                and type(row.questions) is tuple and all(type(q) is str for q in row.questions)
                for row in sections), "malformed QuAC section identity roster")
    require(all(sections[row.group].group == row.group for row in sections), "QuAC component root differs")
    section_hits = [history.hits(row) for row in sections]
    group_hits = {row.group: set() for row in sections}
    for row, hits in zip(sections, section_hits, strict=True):
        group_hits[row.group].update(hits)

    selected = {}
    priorities = set()
    for row in candidates:
        require(isinstance(row, Candidate) and row.tier in tiers and type(row.priority) is tuple
                and len(row.priority) == 2 and type(row.priority[0]) is int
                and row.priority[0] == int(row.tier == "intervening")
                and type(row.priority[1]) is bytes and len(row.priority[1]) == 32
                and type(row.sections) is tuple and len(row.sections) == 2
                and all(type(i) is int and 0 <= i < len(sections) for i in row.sections),
                "bad frozen QuAC candidate priority or location")
        i, j = row.sections
        require((i == j) == (phase == "complete-prefix") and sections[i].group == sections[j].group,
                "frozen QuAC pair is outside its inherited component or phase")
        group = sections[i].group
        require(group not in selected and row.priority not in priorities, "duplicated frozen pair or component")
        priorities.add(row.priority)
        selected[group] = row
    # Preserve the parent's original group traversal and winning pair priorities.
    ordered = tuple(selected)
    original = Counter(selected[group].tier for group in ordered)
    original_counts = {"sections": len(sections), "inherited_groups": len(group_hits),
                       "selected_components_by_tier": {tier: original[tier] for tier in tiers}}
    require(expected_original is None or expected_original == original_counts,
            "QuAC original section/component/tier census does not reproduce")

    classifications, by_reason = defaultdict(Counter), defaultdict(Counter)
    retained = []
    for group in ordered:
        row = selected[group]
        i, j = row.sections
        direct = section_hits[i] | section_hits[j]
        hits = group_hits[group]
        state = "direct" if direct else "component_closure_only" if hits else "retained"
        classifications[row.tier][state] += 1
        direct_reasons = {reason for reason, _ in direct}
        for reason in {reason for reason, _ in hits}:
            label = "direct" if reason in direct_reasons else "component_closure_only"
            by_reason[row.tier, reason][label] += 1
        if not hits:
            retained.append(row)

    group_role_counts = Counter(item for hits in group_hits.values() for item in hits)
    reason_sets = {group: frozenset(reason for reason, _ in hits) for group, hits in group_hits.items()}
    safe = {"study": "kam-quac-named-source-lineage-counts-v1", "phase": phase, "original": original_counts,
            "original_graph_and_pair_priorities_used": True, "model_or_outcomes_read": False,
            "source_roles_issued": False, "missing_roles_treated_as_cleared": False,
            "direct_section_hit_counts": {reason: sum(any(k == reason for k, _ in hits) for hits in section_hits)
                                          for reason in REASONS},
            "inherited_components_touched_by_reason_and_named_authority": {
                reason: {role: count for (kind, role), count in sorted(group_role_counts.items()) if kind == reason}
                for reason in REASONS},
            "selected_component_result_by_tier": {tier: {state: classifications[tier][state] for state in
                ("direct", "component_closure_only", "retained")} for tier in tiers},
            "nonexclusive_selected_reason_by_tier": {tier: {reason: {state: by_reason[tier, reason][state]
                for state in ("direct", "component_closure_only")} for reason in REASONS} for tier in tiers},
            "remaining_if_article_title_and_section_body_only": sum(
                not (reason_sets[group] & {"article_title", "section_body"}) for group in ordered)}
    return Audit(safe, tuple(retained), reason_sets)

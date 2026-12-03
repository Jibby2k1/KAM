#!/usr/bin/env python3
"""Generated-testable upper bound on provenance-disjoint source roles."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import re

COMMISSIONING_FLOOR = 24
ASSESSMENT_FLOOR = 64
ACTIVE = ('commissioning', 'assessment')
ROLES = (*ACTIVE, 'history')
SHA256 = re.compile(r'[0-9a-f]{64}\Z')


@dataclass(frozen=True)
class CarrierLink:
    """A source-owner attested record. Gold coordinates are outside this schema."""
    receipt_ordinal: str
    publisher_role: str
    proposed_role: str
    original_document: str
    annex_or_parent_documents: tuple[str, ...] = ()
    exact_full_bank_sha256: str | None = None
    exact_normalized_question_sha256s: tuple[str, ...] = ()


def require(condition, disposition):
    if not condition:
        raise ValueError(disposition)


def identity_keys(record):
    keys = [('document', record.original_document)]
    keys.extend(('document', upstream) for upstream in record.annex_or_parent_documents)
    if record.exact_full_bank_sha256 is not None:
        keys.append(('bank', record.exact_full_bank_sha256))
    keys.extend(('question', sha) for sha in record.exact_normalized_question_sha256s)
    return keys


def source_ceiling(carriers, scored_publisher_roles=()):
    """Return observable source ceilings without using a table or a gold label."""
    require(carriers, 'empty-source-metadata')
    require(all(x.proposed_role in ROLES and x.publisher_role and x.receipt_ordinal for x in carriers),
            'invalid-source-role')
    require(len({x.receipt_ordinal for x in carriers}) == len(carriers), 'duplicate-metadata-receipt-ordinal')
    require(all(x.original_document and all(x.annex_or_parent_documents) for x in carriers),
            'unattested-original-report-or-annex-key')
    require(all(x.exact_full_bank_sha256 is None or SHA256.fullmatch(x.exact_full_bank_sha256)
                for x in carriers), 'invalid-exact-bank-commitment')
    require(all(all(SHA256.fullmatch(sha) for sha in x.exact_normalized_question_sha256s)
                for x in carriers), 'invalid-exact-question-commitment')
    require(not any(x.proposed_role in ACTIVE and x.publisher_role in scored_publisher_roles for x in carriers),
            'publisher-role-has-prior-model-exposure')
    parents = list(range(len(carriers)))

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}
    for i, record in enumerate(carriers):
        for key in identity_keys(record):
            left, right = sorted((find(i), find(first.setdefault(key, i))))
            parents[right] = left
    groups = defaultdict(set)
    for i, record in enumerate(carriers):
        groups[find(i)].add(record.proposed_role)
    counts = Counter()
    for roles in groups.values():
        if 'history' in roles:
            counts['historically_exposed'] += 1
        elif len(roles) != 1:
            counts['mixed_commissioning_assessment'] += 1
        else:
            counts[next(iter(roles))] += 1
    return {'source_records':len(carriers), 'observable_components':len(groups),
            'protected_commissioning_component_upper_bound':counts['commissioning'],
            'protected_assessment_component_upper_bound':counts['assessment'],
            'mixed_role_components_quarantined':counts['mixed_commissioning_assessment'],
            'history_components_quarantined':counts['historically_exposed'],
            'commissioning_floor':COMMISSIONING_FLOOR, 'assessment_floor':ASSESSMENT_FLOOR,
            'ceiling_can_reach_frozen_floors':counts['commissioning'] >= COMMISSIONING_FLOOR
                                              and counts['assessment'] >= ASSESSMENT_FLOOR,
            'native_source_admitted':False}

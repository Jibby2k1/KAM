#!/usr/bin/env python3
"""Independent connected-component and annex tests on generated identities."""

from collections import defaultdict
from dataclasses import replace
import hashlib
import json

from provenance_ceiling_e682 import ACTIVE, CarrierLink, source_ceiling


def independent_reachability(entries):
    labels = defaultdict(set)
    for i, record in enumerate(entries):
        # Independently form each equivalence class by keyed membership.
        for value in (record.original_document, *record.annex_or_parent_documents):
            labels['origin', value].add(i)
        if record.exact_full_bank_sha256 is not None:
            labels['bank', record.exact_full_bank_sha256].add(i)
        for value in record.exact_normalized_question_sha256s:
            labels['question', value].add(i)
    missing = set(range(len(entries)))
    counts = dict.fromkeys(ACTIVE, 0)
    while missing:
        window = {min(missing)}
        while True:
            expanded = window | set().union(*(members for members in labels.values() if members & window))
            if expanded == window:
                break
            window = expanded
        role_set = {entries[j].proposed_role for j in window}
        if len(role_set) == 1:
            role = next(iter(role_set))
            if role in counts:
                counts[role] += 1
        missing -= window
    return counts


def verify(entries):
    result = source_ceiling(entries)
    independent = independent_reachability(entries)
    assert [result[f'protected_{role}_component_upper_bound'] for role in ACTIVE] == [independent[role] for role in ACTIVE]
    assert result['native_source_admitted'] is False
    return result


def scope_stop(entries, failure, prior_roles=()):
    try:
        source_ceiling(entries, prior_roles)
    except ValueError as error:
        assert str(error) == failure
    else:
        raise AssertionError(failure)


def main():
    baseline = tuple(CarrierLink(f'{role}/{n}',f'author-role/{role}',role,f'report/{role}/{n}')
                     for role, count in zip(ACTIVE,(24,64),strict=True) for n in range(count))
    original = verify(baseline)
    assert original['ceiling_can_reach_frozen_floors']
    # Annex within the same known report leaves the upper bound unchanged.
    annex = CarrierLink('annex/0','author-role/commissioning','commissioning','appendix/0',
                        ('report/commissioning/0',))
    within = verify((*baseline,annex))
    assert within['observable_components'] == original['observable_components']
    # A two-hop cross-role link does not add an apparent independent source.
    cross = replace(annex,annex_or_parent_documents=('report/commissioning/0','report/assessment/0'))
    bridged = verify((*baseline,cross))
    assert bridged['protected_commissioning_component_upper_bound'] == 23
    assert bridged['protected_assessment_component_upper_bound'] == 63
    assert bridged['mixed_role_components_quarantined'] == 1 and not bridged['ceiling_can_reach_frozen_floors']
    # A different reporting ID with an exact original bank match finds history through an annex.
    fingerprint = hashlib.sha256(b'exact complete synthetic bank').hexdigest()
    linked = (*baseline[:24],replace(baseline[24],exact_full_bank_sha256=fingerprint),*baseline[25:])
    history = CarrierLink('historical/archive','closed-author-role','history','exposed/source',('copy/appendix',))
    matched = CarrierLink('historical/copy','closed-author-role','history','copy/appendix',
                          exact_full_bank_sha256=fingerprint)
    already_exposed = verify((*linked, history, matched))
    assert already_exposed['history_components_quarantined'] == 1
    assert already_exposed['protected_assessment_component_upper_bound'] == 63
    by_question = (replace(baseline[0], exact_normalized_question_sha256s=(fingerprint,)),
                   *baseline[1:24], replace(baseline[24], exact_normalized_question_sha256s=(fingerprint,)),
                   *baseline[25:])
    assert verify(by_question)['mixed_role_components_quarantined'] == 1
    distinct_key_spaces = (replace(baseline[0], exact_full_bank_sha256=fingerprint), *by_question[1:])
    assert verify(distinct_key_spaces)['ceiling_can_reach_frozen_floors']
    # Every subset of extra known source links can keep or reduce the ceiling.
    edge_rows = (
        CarrierLink('extra1','author-role/commissioning','commissioning','report/commissioning/0',('report/commissioning/1',)),
        CarrierLink('extra2','author-role/commissioning','commissioning','report/commissioning/1',('report/assessment/0',)),
        CarrierLink('extra3','author-role/assessment','assessment','report/assessment/0',('report/assessment/1',)),
    )
    counts = {}
    for mask in range(8):
        result = verify((*baseline,*(edge for i,edge in enumerate(edge_rows) if mask & (1<<i))))
        counts[mask] = tuple(result[f'protected_{role}_component_upper_bound'] for role in ACTIVE)
    for mask, earlier in counts.items():
        for added, later in counts.items():
            if mask & added == mask:
                assert all(new <= old for old,new in zip(earlier,later,strict=True))
    scope_stop((replace(baseline[0],original_document=''),*baseline[1:]),'unattested-original-report-or-annex-key')
    scope_stop(baseline,'publisher-role-has-prior-model-exposure',('author-role/assessment',))
    scope_stop((*baseline,baseline[-1]),'duplicate-metadata-receipt-ordinal')
    print(json.dumps({'generated_only':True,'isolated_boundary':original,
                      'same_role_annex_boundary':within,'mixed_annex_boundary':bridged,
                      'history_connection_boundary':already_exposed,'extra_edge_subsets_verified':len(counts),
                      'independent_reachability_agrees':True},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()

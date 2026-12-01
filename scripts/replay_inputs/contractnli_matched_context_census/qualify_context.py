"""Check original-pilot matched context geometry without making review material."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import unicodedata

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'contractnli_semantic_pilot'
SOURCE = ROOT.parent/'contractnli_source'
PLAN_SHA = '3f3fee71ba56e9f720c00464461387602c2f8a1f696e50653acc794d49b1d601'
CONNECTORS = {"'",'’','-','‐','‑'}
LABELS = ('Entailment','Contradiction')


@dataclass(frozen=True)
class Projection:
    tokens: tuple[int,int]
    chars: tuple[int,int]
    body_hash: str


def pin(path,expected):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==expected
    return raw


def prior(plan):
    source=OLD/'prepare.py'
    pin(source,plan['original_geometry_preparer_sha256'])
    old_plan=json.loads(pin(OLD/'plan.json',plan['original_geometry_plan_sha256']))
    spec=importlib.util.spec_from_file_location('original_private_scope_preparer',source)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod,old_plan


def wordchar(c):
    return c.isalnum() or unicodedata.category(c).startswith('M') or c=='_'


def whole_boundary(text,index):
    if index in (0,len(text)):
        return True
    left,right=text[index-1],text[index]
    if wordchar(left) and wordchar(right):
        return False
    if left in CONNECTORS and wordchar(right) and index>=2 and wordchar(text[index-2]):
        return False
    if right in CONNECTORS and wordchar(left) and index+1<len(text) and wordchar(text[index+1]):
        return False
    return True


def order(total):
    return sorted(((left,total-left) for left in range(total+1)),key=lambda p:(abs(p[0]-p[1]),p[0]))


def overlap(a,b):
    return a[0]<b[1] and b[0]<a[1]


def project(text,starts,stops,span,padding,expected,codec,survey):
    left_extra,right_extra=padding
    token_left,token_right=span.tokens
    left,right=token_left-left_extra,token_right+right_extra
    if not 0<=left<right<=len(starts):
        return None,{'outside_original_source_bounds'}
    raw_left=starts[left] if left_extra else span.chars[0]
    raw_right=stops[right-1] if right_extra else span.chars[1]
    if not 0<=raw_left<=span.chars[0]<span.chars[1]<=raw_right<=len(text):
        return None,{'source_character_projection_failed_containment'}
    errors=set()
    if not (whole_boundary(text,raw_left) and whole_boundary(text,raw_right)):
        errors.add('splits_source_word')
    if survey.assign_span(starts,stops,raw_left,raw_right)!=(left,right):
        errors.add('full_document_token_projection_mismatch')
    body=text[raw_left:raw_right]
    if len(codec.encode(body,add_special_tokens=False).ids)!=expected:
        errors.add('isolated_retokenized_width_mismatch')
    return Projection((left,right),(raw_left,raw_right),sha256(body.encode('utf-8')).hexdigest()),errors


def gap(a,b):
    return max(a[0],b[0])-min(a[1],b[1])


def unit_results(doc,row,codec,survey,total):
    source=doc['text']
    encoded=codec.encode(source,add_special_tokens=False)
    starts,stops=zip(*encoded.offsets,strict=True)
    official=[tuple(offset) for offset in doc['spans']]
    official_tokens=[survey.assign_span(starts,stops,*offset) for offset in official]
    witness_ids=set(i for annotation in doc['annotation_sets'][0]['annotations'].values() for i in annotation['spans'])
    originals=(row.witness,*row.donors)
    assert len(originals)==3
    for span in originals:
        a,b=span.chars
        assert sha256(source[a:b].encode('utf-8')).hexdigest()==span.rendered_sha256
        assert len(codec.encode(source[a:b],add_special_tokens=False).ids)==row.width
    choices={}
    for split in order(total):
        temporary=[]
        failures=set()
        for role,original in zip(('witness','donor','donor'),originals,strict=True):
            rendered,errors=project(source,starts,stops,original,split,row.width+total,codec,survey)
            temporary.append(rendered)
            failures.update(role+'_'+label for label in errors)
        for first,second in combinations((p for p in temporary if p is not None),2):
            if overlap(first.tokens,second.tokens) or overlap(first.chars,second.chars):
                failures.add('expanded_roles_overlap')
            if first.body_hash==second.body_hash:
                failures.add('expanded_exact_texts_not_distinct')
        for donor in temporary[1:]:
            if donor is None:
                continue
            hits=any(overlap(donor.tokens,official_tokens[i]) or overlap(donor.chars,official[i]) for i in witness_ids)
            if hits:
                failures.add('donor_overlap_with_publisher_annotation_evidence')
        if failures:
            choices[split]=(failures,None)
            continue
        assert all(item is not None for item in temporary)
        w,*donors=temporary
        assert all(item.tokens[1]-item.tokens[0]==row.width+total for item in temporary)
        assert all((old.tokens[0]-new.tokens[0],new.tokens[1]-old.tokens[1])==split
                   for old,new in zip(originals,temporary,strict=True))
        neighbor_reach=sum(i!=row.witness.complete_unit
            and not (overlap(originals[0].tokens,official_tokens[i]) or overlap(originals[0].chars,official[i]))
            and (overlap(w.tokens,official_tokens[i]) or overlap(w.chars,official[i]))
            for i in witness_ids)
        choices[split]=(set(),{
            'retains_at_least_32_token_witness_donor_gap':all(gap(w.tokens,d.tokens)>=32 for d in donors),
            'new_neighboring_official_spans_reached_by_witness_expansion':neighbor_reach,
        })
    return choices


def evaluate(corpus,sample,codec,survey,total):
    rows=[item for pair in sample for item in pair]
    splits=order(total)
    symmetric=splits[0]
    feasible=Counter()
    symmetric_feasible=Counter()
    selected_split=Counter()
    reason_probes=Counter()
    reason_blocked_units=Counter()
    unavoidable_reason_blocked_units=Counter()
    reason_symmetric=Counter()
    successes_by_split=Counter()
    classes={k:Counter() for k in LABELS}
    selected_32=0
    actual_neighbor_counts=Counter()
    success_by_hidden_index=[]
    for row in rows:
        options=unit_results(corpus['documents'][row.document],row,codec,survey,total)
        for reasons,report in options.values():
            assert bool(reasons) == (report is None)
            reason_probes.update(reasons)
        symmetric_errors,symmetric_info=options[symmetric]
        reason_symmetric.update(symmetric_errors)
        if symmetric_info is not None:
            symmetric_feasible[row.direction]+=1
        passed=[(split,info) for split,(errors,info) in options.items() if not errors]
        successes_by_split.update(split for split,_ in passed)
        success_by_hidden_index.append(bool(passed))
        if not passed:
            failures=[reasons for reasons,_ in options.values()]
            assert all(failures)
            reason_blocked_units.update(set.union(*failures))
            unavoidable_reason_blocked_units.update(set.intersection(*failures))
            classes[row.direction]['blocked']+=1
            continue
        split,info=passed[0]
        selected_split[split]+=1
        feasible[row.direction]+=1
        classes[row.direction]['symmetric' if split==symmetric else 'fallback']+=1
        selected_32+=info['retains_at_least_32_token_witness_donor_gap']
        actual_neighbor_counts[info['new_neighboring_official_spans_reached_by_witness_expansion']]+=1
    assert sum(feasible.values())==sum(selected_split.values())==sum(success_by_hidden_index)
    matched_hypotheses=sum(all(success_by_hidden_index[i:i+2]) for i in range(0,len(rows),2))
    count=lambda x:{f'{left}+{right}':x[left,right] for left,right in splits}
    result={
        'added_original_tokens':total,'symmetric_padding':symmetric,'eligible_families_under_fixed_order':sum(feasible.values()),
        'eligible_families_at_symmetric_padding':sum(symmetric_feasible.values()),
        'eligible_families_requiring_fixed_asymmetric_fallback':sum(feasible.values())-sum(symmetric_feasible.values()),
        'blocked_families':len(rows)-sum(feasible.values()),
        'eligible_families_by_publisher_class':{label:feasible[label] for label in LABELS},
        'symmetric_feasible_by_publisher_class':{label:symmetric_feasible[label] for label in LABELS},
        'number_of_hypotheses_with_both_original_matched_classes_feasible':matched_hypotheses,
        'selected_geometry_frequency':count(selected_split),
        'all_source_eligible_families_by_padding_option':count(successes_by_split),
        'padding_options_feasible_simultaneously_across_all_8_families':sum(successes_by_split[s]==8 for s in splits),
        'selected_expansions_retaining_original_minimum_witness_donor_gap_32':selected_32,
        'selected_witness_expansions_reaching_other_official_evidence_span_histogram':dict(actual_neighbor_counts),
        'split_probe_attempts':len(rows)*len(splits),
        'failure_reasons_across_family_split_attempts_can_overlap':dict(reason_probes),
        'failure_reasons_at_symmetric_split_can_overlap':dict(reason_symmetric),
        'failure_reasons_seen_at_least_once_in_blocked_families':dict(reason_blocked_units),
        'failure_reasons_unavoidable_across_every_split_of_blocked_families':dict(unavoidable_reason_blocked_units),
    }
    return result


def fixture():
    assert order(8)[:5]==[(4,4),(3,5),(5,3),(2,6),(6,2)]
    assert order(16)[0]==(8,8) and len(order(16))==17
    assert whole_boundary('ab cd',2) and not whole_boundary('ab cd',1)
    assert not whole_boundary("a'b",1) and not whole_boundary("a'b",2)
    assert not whole_boundary('e\u0301',1)
    assert whole_boundary('— ' ,1)


def main():
    fixture()
    plan=json.loads(pin(ROOT/'plan.json',PLAN_SHA))
    old,prior_plan=prior(plan)
    assert prior_plan['train_member_sha256']==plan['train_member_sha256']
    assert prior_plan['tokenizer_sha256']==plan['tokenizer_sha256']
    lock=json.loads(pin(SOURCE/'lock.json',prior_plan['prior_source_geometry_lock_sha256']))
    bounded_lock=json.loads(pin(SOURCE/'bounded-lock.json',prior_plan['prior_bounded_geometry_lock_sha256']))
    pin(SOURCE/'survey.py',lock['source_code_sha256'])
    pin(SOURCE/'bounded_donors.py',bounded_lock['sources']['source'])
    pin(old.TOKENIZER,plan['tokenizer_sha256'])
    corpus=json.loads(pin(old.TRAIN,plan['train_member_sha256']))
    sys.path.insert(0,str(SOURCE))
    import survey
    import bounded_donors as bounded
    codec=Tokenizer.from_file(str(old.TOKENIZER))
    priority=old.priorities(prior_plan)
    candidates,_,_=old.inventory(corpus,codec,survey,bounded,prior_plan,priority)
    sample,shared=old.selected_sample(candidates,4,priority)
    assert sample is not None and len(candidates)==699 and shared==9
    cases=[r for pair in sample for r in pair]
    assert len({row.family for row in cases})==len(cases)==8
    assert len({row.hypothesis for row in cases})==plan['expected_original_distinct_hypothesis_pairs']
    assert Counter(row.direction for row in cases)==plan['expected_original_publisher_class_counts']
    assert all(e.hypothesis==c.hypothesis and e.band==c.band for e,c in sample)
    primary=evaluate(corpus,sample,codec,survey,plan['primary_added_source_tokens'])
    sensitivity=None
    if primary['eligible_families_under_fixed_order']!=8:
        sensitivity=evaluate(corpus,sample,codec,survey,plan['conditional_sensitivity_added_source_tokens'])
    output={
        'protocol':plan['protocol']+'-receipt','plan_sha256':PLAN_SHA,
        'geometry_code_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'original_geometry_preparer_sha256':plan['original_geometry_preparer_sha256'],
        'original_publisher_classes':plan['expected_original_publisher_class_counts'],
        'original_unique_hypothesis_pairs':len(sample),'original_total_source_families_recreated':len(cases),
        'repeated_original_training_source_mechanism_only':True,
        'fits_the_original_4_by_4_matched_roster_at_16_token_expansion':primary['eligible_families_under_fixed_order']==8,
        'fits_the_original_4_by_4_matched_roster_at_8_token_sensitivity':None if sensitivity is None else sensitivity['eligible_families_under_fixed_order']==8,
        'primary':primary,'conditional_eight_token_sensitivity':sensitivity,
        'previous_private_packets_votes_or_truth_opened':0,'publisher_development_test_or_model_data_opened':0,
        'new_review_examples_or_packets_created':0,'semantic_necessity_or_sufficiency_assessed':False,
    }
    old.write_private(ROOT/'aggregate-receipt.json',output)
    print('Verified blind-geometry reconstruction and completed the count-only context feasibility.')


if __name__=='__main__':
    os.umask(0o077)
    main()

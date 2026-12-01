"""Count an exact-geometry donor scope screen over disjoint ContractNLI training groups."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'contractnli_semantic_pilot'
SOURCE = ROOT.parent/'contractnli_source'
PLAN_SHA = 'e09c0f004d2fe1bb70cb9a639c63dba812526815b3b111c33e9499b9d45c73bf'
LABELS = ('Entailment','Contradiction')


def read_pin(path,pin):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==pin
    return raw


def load_preparer(plan):
    reference=OLD/'prepare.py'
    read_pin(reference,plan['previous_geometry_preparer_sha256'])
    spec=importlib.util.spec_from_file_location('original_blind_geometry',reference)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def screen(plan):
    rules={name:re.compile(pattern) for name,pattern in plan['trigger_patterns'].items()}

    def risks(text):
        normalized=' '.join(unicodedata.normalize('NFKC',text).casefold().split())
        return {name for name,pattern in rules.items() if pattern.search(normalized)}

    assert risks('Annual reports are archived by the office.')==set()
    assert risks('The term MEANS a bulletin. Subject to Section 3.2, other filings are optional.')=={
        'definition','qualification','cross_reference'}
    assert risks('Permitted notice is supplied unless otherwise stated.')=={'qualification'}
    return risks


def screened_selector(old):
    # Keep the pinned original geometry body intact except for a declared
    # text veto and a constraint on the pair's existing padding counts.
    raw=inspect.getsource(old.choose_donors)
    changes={
        'protected_chars, focal, priority, unit):':
            'protected_chars, focal, priority, unit, risks, exact_padding):',
        '        body = text[a:b]\n        if len(tokenizer.encode(body,add_special_tokens=False).ids) != width:':
            '        body = text[a:b]\n        if risks(body) or (exact_padding is not None and extra not in exact_padding):\n'
            '            continue\n        if len(tokenizer.encode(body,add_special_tokens=False).ids) != width:',
        '        for other in eligible:\n            if overlap(item.tokens,other.tokens)':
            '        for other in eligible:\n'
            '            if exact_padding is not None and tuple(sorted((item.added_tokens,other.added_tokens))) != exact_padding:\n'
            '                continue\n            if overlap(item.tokens,other.tokens)',
    }
    for before,after in changes.items():
        assert raw.count(before)==1
        raw=raw.replace(before,after)
    namespace=dict(old.choose_donors.__globals__)
    exec(compile(raw,'<pinned-geometry-with-fixed-qualifier-veto>','exec'),namespace)
    return namespace['choose_donors']


def census(corpus,tokenizer,old,survey,bounded,rows,priority,risks):
    audited=Counter()
    by_direction={label:Counter() for label in LABELS}
    flag_types=Counter()
    selected={'original_geometry':[], 'screened_exact_padding':[], 'screened_flexible_padding':[]}
    choose=screened_selector(old)
    docs=corpus['documents']

    @lru_cache(maxsize=8)
    def context(document):
        doc=docs[document]
        text=doc['text']
        encoded=tokenizer.encode(text,add_special_tokens=False)
        starts,stops=zip(*encoded.offsets,strict=True)
        official=[tuple(pair) for pair in doc['spans']]
        mapped=[survey.assign_span(starts,stops,*pace) for pace in official]
        protected={i for row in doc['annotation_sets'][0]['annotations'].values() for i in row['spans']}
        return (text,tokenizer,survey,bounded,starts,stops,mapped,official,
                sorted(mapped[i] for i in protected),sorted(official[i] for i in protected))

    for row in sorted(rows,key=lambda item:(item.document,item.hypothesis,item.direction,item.band)):
        selected['original_geometry'].append(row)
        original=row.donors
        geometry=tuple(sorted(d.added_tokens for d in original))
        args=context(row.document)
        text=args[0]
        flags=[risks(old.rendered(text,span)) for span in original]
        for found in flags:
            flag_types.update(found)
        marks=bool(flags[0])+bool(flags[1])
        cell=by_direction[row.direction]
        for counts in (audited,cell):
            counts['original_geometry_rows']+=1
            counts['baseline_donors_screened']+=len(original)
            counts['baseline_donors_with_markers']+=marks
            counts[f'baseline_rows_with_{marks}_flagged_donors']+=1
        if not marks:
            # The audit confirms the unchanged deterministic priority survives the veto.
            primary=choose(*args,row.witness,priority,(row.document,row.hypothesis,row.direction),risks,geometry)
            assert primary==original
            flexible=original
            audited['original_clean_pairs_replayed_exactly']+=1
        else:
            primary=choose(*args,row.witness,priority,(row.document,row.hypothesis,row.direction),risks,geometry)
            flexible=choose(*args,row.witness,priority,(row.document,row.hypothesis,row.direction),risks,None)
            assert primary is None or flexible is not None
        for lane, donors in (('screened_exact_padding',primary),('screened_flexible_padding',flexible)):
            for counts in (audited,cell):
                counts[f'{lane}_available_rows']+=bool(donors)
                counts[f'{lane}_replacement_rows_among_flagged']+=bool(marks and donors)
                counts[f'{lane}_unfilled_rows']+=donors is None
            if donors is None:
                continue
            assert all(not risks(old.rendered(text,donor)) for donor in donors)
            assert len(donors)==2 and all(0<=donor.added_tokens<=8 for donor in donors)
            assert all(donor.tokens[1]-donor.tokens[0]==row.width for donor in donors)
            assert len({span.rendered_sha256 for span in (*donors,row.witness)})==3
            if lane=='screened_exact_padding':
                assert tuple(sorted(d.added_tokens for d in donors))==geometry
            selected[lane].append(replace(row,donors=donors))
    for counts in (audited,*by_direction.values()):
        for lane in ('screened_exact_padding','screened_flexible_padding'):
            assert counts[f'{lane}_available_rows']+counts[f'{lane}_unfilled_rows']==counts['original_geometry_rows']
            assert counts[f'{lane}_replacement_rows_among_flagged']+counts['baseline_rows_with_0_flagged_donors']==counts[f'{lane}_available_rows']
        assert counts['baseline_rows_with_1_flagged_donors']+2*counts['baseline_rows_with_2_flagged_donors']==counts['baseline_donors_with_markers']
    return audited,by_direction,flag_types,selected


def balanced_capacity(rows,old,priority):
    families={label:{row.family for row in rows if row.direction==label} for label in LABELS}
    eligible,contradict=families.values()
    witness,hypotheses=old.selected_sample(rows,4,priority)
    if witness is not None:
        assert len(witness)==4 and len({row.family for pair in witness for row in pair})==8
    return {
        'family_count_by_publisher_class':{label:len(values) for label,values in families.items()},
        'independent_family_union':len(eligible|contradict), 'cross_class_family_overlap':len(eligible&contradict),
        'exact_balanced_groups_per_class_ignoring_hypothesis_and_width':min(len(eligible),len(contradict),len(eligible|contradict)//2),
        'hypotheses_with_some_matched_document_width_band':hypotheses,
        'geometric_four_width_matched_hypotheses_with_disjoint_label_pairs_exist':witness is not None,
    }


def main():
    plan=json.loads(read_pin(ROOT/'plan.json',PLAN_SHA))
    old=load_preparer(plan)
    old_plan=json.loads(read_pin(OLD/'plan.json',plan['previous_geometry_plan_sha256']))
    assert old_plan['train_member_sha256']==plan['training_member_sha256']
    assert old_plan['tokenizer_sha256']==plan['tokenizer_sha256']
    original_lock=json.loads(read_pin(SOURCE/'lock.json',old_plan['prior_source_geometry_lock_sha256']))
    bounded_lock=json.loads(read_pin(SOURCE/'bounded-lock.json',old_plan['prior_bounded_geometry_lock_sha256']))
    read_pin(SOURCE/'survey.py',original_lock['source_code_sha256'])
    read_pin(SOURCE/'bounded_donors.py',bounded_lock['sources']['source'])
    read_pin(old.TOKENIZER,plan['tokenizer_sha256'])
    corpus=json.loads(read_pin(old.TRAIN,plan['training_member_sha256']))
    sys.path.insert(0,str(SOURCE))
    import survey
    import bounded_donors as bounded
    bounded.fixture()
    test_risks=screen(plan)
    codec=Tokenizer.from_file(str(old.TOKENIZER))
    geometry_priority=old.priorities(old_plan)
    original,_,_=old.inventory(corpus,codec,survey,bounded,old_plan,geometry_priority)
    sample,_=old.selected_sample(original,4,geometry_priority)
    assert sample is not None
    exclude={candidate.family for pair in sample for candidate in pair}
    assert len(exclude)==8 and len(original)==699
    retained=[row for row in original if row.family not in exclude]
    assert len({row.family for row in original})-len({row.family for row in retained})==8
    totals,by_class,markers,filtered=census(corpus,codec,old,survey,bounded,retained,geometry_priority,test_risks)
    assert all(not any(row.family in exclude for row in rows) for rows in filtered.values())
    result={
        'protocol':plan['protocol']+'-receipt','plan_sha256':PLAN_SHA,
        'census_code_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'old_geometry_preparer_sha256':plan['previous_geometry_preparer_sha256'],
        'original_pilot_families_excluded_from_all_census_lanes':len(exclude),
        'original_deduplicated_geometry_rows_before_family_purge':len(original),
        'deduplicated_geometry_rows_removed_with_old_pilot_families':len(original)-len(retained),
        'aggregate_paired_source_counts':dict(totals),
        'paired_counts_by_publisher_reference_class':{label:dict(counts) for label,counts in by_class.items()},
        'original_donor_marker_class_counts_can_overlap':dict(markers),
        'family_and_hypothesis_capacity':{name:balanced_capacity(rows,old,geometry_priority) for name,rows in filtered.items()},
        'same_witness_and_standalone_width_held_for_each_comparison':True,
        'publisher_train_only':True,'private_prior_packet_vote_or_scorekeeper_files_read':0,
        'publisher_development_or_test_members_opened':0,'new_review_packets_or_model_rows_created':0,
        'semantic_irrelevance_judgments_created':0,
    }
    old.write_private(ROOT/'aggregate-receipt.json',result)
    print('Verified count-only donor-screen geometry census on the eight-family-purged training member.')


if __name__=='__main__':
    os.umask(0o077)
    main()

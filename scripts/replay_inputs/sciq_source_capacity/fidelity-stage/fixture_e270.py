"""Generated no-network provenance, answer custody, choice balance and natural donor fixtures."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile
import json
import re
from math import isclose

import label_free_json
from evidence_e270 import Donor, evaluate_role, origin_members, source_donors
from geometry_e264 import content
from local_options_e270 import authorization, grade, official_options
from source_audit_e270 import ROLE_ORDER, canon, components, normalize_hash, qualify, row_spans, sentences, source_rows
from transport_e270 import channel, inspect, lock, pack, pin


class WordTokenizer:
    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens
        words=list(re.finditer(r'\w+|[^\w\s]',text))
        return SimpleNamespace(ids=[m.group() for m in words],offsets=[m.span() for m in words])


def stopped(f):
    try:
        f()
    except (ValueError,OSError):
        return
    raise AssertionError('expected generated gate failure')


def native(q,support):
    return {'question':q,'support':support,'correct_answer':{'NEVER-DECODE':['[}\\"',1]},
            'distractor1':'NEVER-DECODE','distractor2':'NEVER-DECODE','distractor3':'NEVER-DECODE'}


def generated_transport(cfg,tmp):
    data={'train':[native('Where clouds form?', 'Clouds contain many small drops of water.'),
                   native('An invented independent item?', 'Stars shine from a vast mass of plasma.'),
                   native('What about waves?', 'Water takes the shape of its container.')],
          'validation':[native('Where clouds form?', 'Clouds scatter many small bright light particles.'),
                        native('What stable thing can remain?', 'A material can resist a change in shape.')],
          'test':[native('What about waves?', 'Water flows downhill from the reservoir.'),
                  native('What stable thing can remain?', 'A substance may retain a shape over time.')]}
    y=tmp/'generated.zip'
    with ZipFile(y,'w',compression=ZIP_DEFLATED) as f:
        for role in ROLE_ORDER:
            f.writestr(cfg['roles'][role]['member'],json.dumps(data[role],ensure_ascii=False,indent=2))
        f.writestr('unrelated/private.json','never open')
    raw=y.read_bytes()
    local={**cfg,'archive':{**cfg['archive'],'bytes':len(raw),'sha256':pin(raw)},
           'roles':{r:{**cfg['roles'][r],'rows':len(d)} for r,d in data.items()}}
    files=inspect(y,local)
    assert len(files)==3 and files['train']['expected_rows']==3
    stopped(lambda:inspect(y,{**local,'archive':{**local['archive'],'sha256':'0'*64}}))
    stopped(lambda:channel(BytesIO(raw+b'x'),len(raw)))
    assert channel(BytesIO(raw),len(raw))==raw
    raw_parser=label_free_json.decode_value
    def guard(value):
        assert b'NEVER-DECODE' not in value
        return raw_parser(value)
    with patch.object(label_free_json,'decode_value',guard):
        decoded,digests=source_rows(y,local,('question','support'))
    assert [len(decoded[r]) for r in ROLE_ORDER]==[3,2,2] and len(digests)==3
    assert all(set(q)=={'question','support'} for v in decoded.values() for q in v)
    keys={normalize_hash('What about waves?')},{normalize_hash('A substance may retain a shape over time.')},'synthetic authorized projection'
    summary,(groups,roles,touched)=qualify(decoded,cfg,keys)
    assert [len(roles[r]) for r in ROLE_ORDER]==[1,1,2]
    assert summary['conventional_publisher_test_rows']==2 and summary['role_source_counts']['test']['openbookqa_exact_clean_components']==0
    assert len(touched)==2
    assert sentences('Dr. Allen saw bright clouds moving over the tall hills. A second valid clue appears near the hill.',6,48)==(
        'Dr. Allen saw bright clouds moving over the tall hills.','A second valid clue appears near the hill.')
    assert len(list(row_spans(b'[ {"q":"{}\\\""} ]'))) == 1
    stopped(lambda:list(row_spans(b'[{},]')))


def conventional(cfg,tmp):
    authored={'correct_answer':'a correct choice','distractor1':'red tooth','distractor2':'blue square','distractor3':'heavy stick'}
    assigned=official_options([authored]*1000,'test',cfg['standard_option_domains'])
    assert [sum(letter==label for _,letter in assigned) for label in 'ABCD']==[250]*4
    assert all(choices['ABCD'.index(label)]==authored['correct_answer'] for choices,label in assigned)
    report=grade([[9.,0.,0.,0.],[0.,0.,0.,0.],[0.,1.,3.,5.]],['A','A','B'])
    assert report['correct']==report['strict_ties']==1 and isclose(report['accuracy'],1/3) and report['mean_nll']>0
    auth={'status':'authorized-owner-local-sciq-label-processing','source_aggregate_sha256':'a'*64,
          'roles':['validation','test'],'cluster_transfer':False,'purpose':'standard-qa-and-blind-structural-options'}
    path=tmp/'fake-authority.json'
    path.write_bytes(pack(auth))
    authorization(path,pin(pack(auth)),'a'*64)
    stopped(lambda:authorization(path,pin(pack(auth)),'b'*64))
    return len(assigned)


def evidence(cfg):
    settings=cfg['evidence']
    original='Clouds scatter many small bright light particles.'
    valid='Clouds contain many small drops of water.'
    repeated='Clouds release many wet heavy drops at daylight.'
    bad='Clouds cover winter lake with still ice.'
    data={'train':[{'question':'In an invented prior context?', 'support':valid+' '+repeated},
                   {'question':'Another separate training context?', 'support':repeated+' '+bad}],
          'validation':[{'question':'Where clouds gather above?', 'support':original}], 'test':[]}
    g,roles=components(data)
    banks,attrition=source_donors(data,g,roles,set(),set(),settings)
    assert attrition['duplicated_across_train_components_excluded']==1
    assert {x.text for vals in banks.values() for x in vals}=={valid,bad}
    fake=[{'ordinal':0,'code':'invented','component_in_project_role':True,'scoped_openbookqa_intersection':False,
           'choices':['night sky','winter lake','spring day','summer field']}]
    domain=[Donor(20,x,content(canon(x))) for x in (valid,bad)]
    got=evaluate_role('validation',data['validation'],fake,g,roles['validation'],set(),origin_members(data,g,settings),
                      domain,WordTokenizer(),settings)
    assert got['maximum_matched_components']==1
    wrong_origin={canon(original):{g['validation',0],777}}
    got=evaluate_role('validation',data['validation'],fake,g,roles['validation'],set(),wrong_origin,domain,WordTokenizer(),settings)
    assert got['maximum_matched_components']==0 and got['screen_counts']['origin_sentences_shared_by_multiple_eval_components']==1
    no_gold_leak=[{**fake[0],'choices':['small bright','winter lake','spring day','summer field']}]
    got=evaluate_role('validation',data['validation'],no_gold_leak,g,roles['validation'],set(),origin_members(data,g,settings),
                      domain,WordTokenizer(),settings)
    assert got['maximum_matched_components']==0 and got['screen_counts']['origin_sentences_repeating_an_entire_option']==1


def main():
    cfg=lock()
    with TemporaryDirectory() as temp:
        generated_transport(cfg,Path(temp))
        n=conventional(cfg,Path(temp))
    evidence(cfg)
    print(pack({'status':'pass','generated_only':True,'standard_balanced_roles_fixture_rows':n,'exact_archive_role_headers_verified':3,
                'held_author_labels_decoded':0,'generated_four_choice_nll_and_ties':True,
                'answer_value_projection_guard':True,'generated_literal_answer_and_duplicate_sentence_stops':True,
                'local_custody_scope_gate_passed':True}).decode(),end='')


if __name__=='__main__':
    main()

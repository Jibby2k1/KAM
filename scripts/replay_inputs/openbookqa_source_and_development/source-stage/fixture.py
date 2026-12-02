"""Generated OpenBookQA source-join, transport custody and official score fixtures."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from math import isclose,log
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from score import decide,reduce
from source_custody import aligned,get_entry,partition,render,surface_hash,token_readout
from transport import file_digest,inspect_zip,members,record


HERE=Path(__file__).resolve().parent


def reject(fn):
    try: fn()
    except ValueError: return
    raise AssertionError('An invalid source or score claim was accepted')


def make(i,question,fact,answer='C'):
    return {'id':str(i),'question':{'stem':question,'choices':[{'label':c,'text':v} for c,v in zip('ABCD',
       ('rising tide','cold stone','yellow leaf','bright torch'))]},'answerKey':answer,'fact1':fact}


def run(lock,tokenizer):
    from tokenizers import Tokenizer

    a=[make(1,'Which high-order cue belongs?', 'shared facts'),make(2,'Where are new cues?', 'fresh new fact'),
        make(3,'Was this earlier seen?', 'prior-component')]
    b=[make(4,'Holdout row?', 'SHARED facts'),make(5,'Unseen new cue test?', 'separated fact')]
    labels=lock['labels']
    verified,f=aligned(a,list(reversed(a)),labels,3)
    other,g=aligned(b,list(reversed(b)),labels,2)
    boundary,parents,counts=partition({'development':verified,'held':other},{**f,**g},{surface_hash('was this earlier seen')})
    assert [x[0] for x in boundary]==['2']
    assert counts['shared_original_fact_or_question_groups']==1 and counts['direct_prior_questions_by_role']=={'development':1,'held':0}
    assert parents['1']==parents['4'] and parents['2']!=parents['4']
    wrong=deepcopy(a)
    wrong[0]['question']['choices'][0]['text']='unmatched source choices'
    reject(lambda:aligned(a,wrong,labels,3))
    bad=deepcopy(a); bad[0]['answerKey']='D'
    reject(lambda:aligned(a,bad,labels,3))
    report=decide(['B','C','D','A'],[0.,9.,9.,0.],'C')
    assert report[0]=='C' and report[2] and report[1]>=0
    assert isclose(decide(labels,[0.,0.,0.,0.],'A')[1],log(4),abs_tol=1e-12)
    assert isclose(decide(labels,[1e200]*4,'A')[1],log(4),abs_tol=1e-12)
    p=[{'code':'one','display_labels':labels},{'code':'two','display_labels':labels}]
    native=[{'code':'one','official_id':'unknown-authored-1','correct_display_label':'B'},
            {'code':'two','official_id':'unknown-authored-2','correct_display_label':'D'}]
    s=[{**p[0],'label_logits':[0.,1.,0.,0.]},{**p[1],'label_logits':[0.,1.,0.,0.]}]
    summary=reduce(p,s,native,2)
    assert summary['questions']==2 and summary['accuracy']==summary['canonical_single_prediction_accuracy']==.5
    reject(lambda:reduce(p,list(reversed(s)),native,2))
    reject(lambda:reduce(p,s[:1],native,2))

    assert file_digest(tokenizer)==lock['prompt']['tokenizer_sha256']
    t=Tokenizer.from_file(str(tokenizer))
    queried=render(verified[0],lock['prompt'])
    read=token_readout(t,queried,labels)
    assert len(set(read))==4
    assert token_readout(t,render(other[0],lock['prompt']),labels)==read
    spec=lock['archive']
    with TemporaryDirectory() as d:
        src=Path(d)/'generated.zip'
        with ZipFile(src,'w') as z:
            for name in sorted(members(spec)):
                z.writestr(name,'generated transport only')
            z.writestr(spec['member_base']+'Main/train.jsonl','sealed generated noninput')
        one={**spec,'bytes':src.stat().st_size,'sha256':file_digest(src)}
        x=inspect_zip(src,one)
        assert len(x['declared_only_members'])==5 and not x['native_members_decoded']
        reject(lambda:inspect_zip(src,{**one,'sha256':sha256(b'wrong').hexdigest()}))
    return {'status':'generated-source-and-score-fixtures-pass','synthetic_only':True,
            'main_additional_same_source_join_and_failure_cases':True,
            'fixed_train_closed_and_transitive_fact_groups_calibration':True,'one_label_canonical_denominator_and_nll':True,
            'exact_full_source_order_required_before_held_grading':True,'pinned_tokenizer_one_token_id_per_letter':True,
            'exact_zip_metadata_and_member_guard_checks':True,'native_benchmark_rows_opened':False}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    c=p.parse_args()
    print(record(c.out,run(json.loads((HERE/'E252_LOCK.json').read_bytes()),c.tokenizer)))

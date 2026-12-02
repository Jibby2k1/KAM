"""Independent generated checks for E197 rendering, alignment, and role custody."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from common import HERE, digest, key, plan, require, write
import grade
import prepare_source as prep
from reader import pack, roster, scalar_truth, synthetic


def render_fixture(tokenizer,cfg):
    tok=prep.open_tokenizer(tokenizer,cfg)
    labels=prep.role_predictions(tok,cfg)
    e=('first-test','second-test')
    metadata={e[0]:{'publisher_local_date':'2025-05-15','publisher_local_clock_label':'09:15 Eastern'},
              e[1]:{'publisher_local_date':'2025-06-17','publisher_local_clock_label':'09:15 Eastern'}}
    r={'address':{'series':'SERIES-ONE','reference':'2025-04'},'observations':[{'value':'21.1000'},{'value':'21.1000'}]}
    s={'address':{'series':'SERIES-TWO','reference':'2025-04'},'observations':[{'value':'22.1100'},{'value':'19.0400'}]}
    before={'as_of_utc':'2025-06-17T13:14:59Z'}
    after={'as_of_utc':'2025-06-17T13:16:00Z'}
    geo=(e,set(),{-1:before,60:after},{-1:0,60:2})
    views,score,groups=prep.render(r,s,metadata,geo,1,1,1)
    require(groups==[0,1,0,2],'stable Decimal pooling fixture')
    parts={}
    for q,v,text in views:
        pre,answers=text.split('\nChoices:\n')
        options=answers.splitlines()[:4]
        parts[q,v]=(pre,[a[3:] for a in options],text)
        require(text.count('09:15 Eastern')==2 and 'series: SERIES-ONE; reference month: 2025-04.' in text,
                'rendered exact source or target address differs')
        require(pre.index('2025-06-17, published')<pre.index('2025-05-15, published')
                and pre.index('SERIES-TWO |')<pre.index('SERIES-ONE |'),'generated display balance fixture')
        require(len(prep.tokenize(tok,text,labels,cfg))>0,'one-token answer splice failed')
    require(all(parts[q,0][0]==parts[q,1][0] and parts[q,0][1]==list(reversed(parts[q,1][1])) for q in (0,1)),
            'mirror changes evidence or fails to reverse all option labels')
    require(parts[0,0][0].replace('09:14:59','09:16:00')==parts[1,0][0] and parts[0,0][1]==parts[1,0][1],
            'cutoff changes evidence or answer choices')
    require(score[0]['truth']==0 and score[1]['truth']==2 and score[0]['baselines']['valid_time_only']==2
            and score[0]['slot_to_cell']==[[1,2,3,0],[0,3,2,1]],'generated gold or mirror association differs')
    require(prep.matching('abcd',{'a':['b','c'],'b':['a','d'],'c':['a','d'],'d':['b','c']},'fixed')['a']!='a',
            'generated perfect matching lacks distinct addresses')
    return labels


def grade_fixture(root,cfg,labels,mode):
    identity={'study':cfg['study'],'role':'dev'}
    psha=digest(HERE/'plan.json')
    proto=digest(HERE/'PROTOCOL.md')
    n=cfg['source_roles']['dev']
    gold=[]
    scores=[]
    mode_has_signal=mode!='failed_competence'
    for i in range(n):
        stable=i%2==0
        cuts=[]; permutation=[1,2,3,0]; reverse=list(reversed(permutation))
        for q,truth in enumerate((0,2)):
            cuts.append({'truth':truth,'slot_to_cell':[permutation,reverse],
                         'baselines':{'typed_oracle':truth,'earliest':0,'latest':2,'valid_time_only':2*(i%2)}})
            for v,order in enumerate((permutation,reverse)):
                score=[8 if mode_has_signal and x==truth else 0 for x in order]
                scores.append({'id':i,'cutoff':q,'mirror':v,'label_logits':score})
        gold.append({'id':i,'stratum':'mature_unchanged' if stable else 'current_changed',
                     'parent':str(110+i%3),'value_groups':[0,1,0,1] if stable else [0,1,2,3],'cutoffs':cuts})
    require([(r['id'],r['cutoff'],r['mirror']) for r in scores]==roster(n),'generated roster differs')
    gold_path=root/'private-gold.json'
    gold_sha=write(gold_path,{**identity,'rows':gold})
    src=root/'source.json'
    wire_pin='f'*64
    source_pin=write(src,{**identity,'rows':n,'presentations':4*n,'label_ids':labels,'width_buckets':{'256':4*n},
              'plan_sha256':psha,'protocol_sha256':proto,'source_corpus_commitment_sha256':cfg['source_corpus_commitment_sha256'],
              'wire_sha256':wire_pin,'scorer_sha256':gold_sha,'input_qualification':{'groups':6,
              'typed_oracle_source_value_crosschecks':3*n,'complete_distractor_matching':True,'all_layout_factors_orthogonally_balanced':True},
              'only_authorized_role_parsed_or_digested':True,'scorer_wire_separate':True,'dev_decision_sha256':None})
    tag=key(cfg['checkpoints'][0])
    score_path=root/f'private-{tag}.json'
    score_pin=write(score_path,{**identity,'checkpoint':tag,'adapter_sha256':None,'wire_sha256':wire_pin,
                               'source_receipt_sha256':source_pin,'scores':scores})
    admission=write(root/'generated-admission.json',{**identity,'go':True,'projected_all_in_seconds':12.,'peak_bytes':5,
                     'role_wire_opened':False,'source_receipt_sha256':source_pin,'checkpoints':{tag:{}}})
    seal=write(root/'score-seal.json',{**identity,'plan_sha256':psha,'protocol_sha256':proto,'source_receipt_sha256':source_pin,
               'dev_decision_sha256':None,'model_scoring_complete':True,'role_wire_opened_after_generated_admission':True,
               'labels_consumed_by_runner':False,'runtime':cfg['runtime'],'timing_scope':'generated fixture',
               'scoring_wall_seconds':10.,'observed_timings':{tag:{}},'admission_sha256':admission,'scores':{tag:score_pin}})
    write(root/'terminal.json',{'status':'sealed-complete','score_seal_sha256':seal,'role':'dev'})
    output=root/'decision.json'
    args=SimpleNamespace(role='dev',source=src,source_sha=source_pin,dev_decision=None,dev_sha=None,run=root,
                         seal=seal,gold=gold_path,output=output)
    if mode=='bad_score_commitment':
        with score_path.open('a') as stream:
            stream.write('\n')
        try:
            with patch.object(grade,'checked',wraps=grade.checked) as opened:
                grade.grade(args)
        except ValueError:
            require(all(x.args[0]!=gold_path for x in opened.call_args_list) and not output.exists(),
                    'invalid checkpoint was allowed to open scorer map')
        else:
            raise AssertionError('tampered score should close grade and scorer map')
        return
    try:
        with redirect_stdout(StringIO()):
            grade.grade(args)
    except SystemExit as error:
        require(mode=='failed_competence' and error.code==2 and output.exists(),
                'failed scalar gate does not preserve its aggregate or correctly exit')
        try:
            prep.verify_dev_gate(output,digest(output),cfg)
        except ValueError:
            return
        raise AssertionError('negative dev decision opened held')
    require(mode=='valid_competence' and prep.verify_dev_gate(output,digest(output),cfg)['competence']['passed'],
            'valid fixture cannot activate held authorization')
    points=prep.verify_dev_gate(output,digest(output),cfg)['competence']['untouched']
    require(all(v==1 for v in points.values()),'correct full and mirrored choice lost')


def main(args):
    import torch
    cfg=plan()
    labels=render_fixture(args.tokenizer,cfg)
    cases=synthetic(4,64,41417)
    batch=pack(torch,cases,64,128000,'cpu',labels)
    require(scalar_truth(torch,batch,cases,64,128000),'padding and exact next-choice carrier check failed')
    require(grade.trial([3,3,3,3],0,[0,1,0,1])['joint_tie']
            and grade.trial([3,3,3,3],0,[0,1,0,1])['edition_tie']
            and grade.trial([3,3,3,3],0,[0,1,0,1])['value_tie'],
            'exact tie policy failed')
    for mode in ('valid_competence','failed_competence','bad_score_commitment'):
        with TemporaryDirectory(prefix='e197-generated-') as d:
            grade_fixture(Path(d),cfg,labels,mode)
    pending=SimpleNamespace(role='held',dev_decision=None,dev_sha=None)
    with patch.object(prep,'get_source',side_effect=AssertionError('unauthorized source was opened')):
        try:
            prep.prepare(pending)
        except ValueError:
            pass
        else:
            raise AssertionError('held release should reject with no exact pass receipt')
    result={'generated_only':True,'authenticated_scorer_tamper_stops_before_gold':True,
            'failed_dev_preserves_count_and_rejects_held':True,'positive_generated_gate_and_threshold_denominators':True,
            'balanced_mirror_and_cutoff_text_roundtrip':True,'exact_a_b_c_d_completion_tokens':labels,
            'strict_cutoff_blind_baselines_and_marginal_ties':True,'left_padding_causal_truth_table_exact':True,
            'held_source_hook_never_called_before_gate':True,'weights_loaded':False,'cuda_used':False}
    print('E197 generated CPU qualification',write(args.output,result,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    main(p.parse_args())

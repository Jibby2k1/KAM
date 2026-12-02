"""Exercise complete generated seven-arm custody, release and paired-family grading."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common import HERE, digest, key, plan, require, write
from grade_e220 import main
from reader_e220 import frozen_checkpoints
from source_e220 import verify_release


def stamp(value):
    from hashlib import sha256
    return sha256(value.encode()).hexdigest()


def generated(root,role,cfg,decision=None):
    root.mkdir()
    dep=digest(decision) if decision else None
    canon={}
    cases=[]
    labels=[]
    values={}
    views=cfg['knownness_views']
    for n in range(96):
        major=f'{11+n%11:02d}'
        keys=[f'{major}-{1000+j:04d}.00' for j in range(9)]
        canon.update({c:[20+j] for j,c in enumerate(keys[:-1])})
        pid=stamp(f'generated:{role}:{n}')
        qids={v:stamp(f'{pid}:{v}') for v in views}
        case={'pair_id':pid,'row_codes':keys[:-1],'width':96,'cues':[
              {'sighting':[50],'query_ids_by_count':{'1':qids['known_once'],'2':qids['known_repeated']}},
              {'sighting':[52],'query_ids_by_count':{'1':qids['absent_once'],'2':qids['absent_repeated']}},
              {'sighting':[55],'query_ids_by_count':{'1':qids['different_owner_once']}}]}
        cases.append(case)
        for v,q in qids.items():
            gold=keys[0] if v.startswith('known') else (keys[-1] if v.startswith('absent') else keys[1])
            labels.append({'pair_id':pid,'query_id':q,'view_role':v,'exact_expected_visible_owner':gold if gold in keys[:-1] else None,
                           'source_exact_owner':gold,'major_component':major})
            values[q]=(pid,keys.index(gold) if gold in keys[:-1] else None)
    wire=root/'wire.json'
    w=write(wire,{'study':cfg['study'],'role':role,'prompt_parts':{'start':[128000,10],'sighting':[11],'repeat':[12],
                  'options':[[13],[14]]},'deduplicated_canonical_title_ids':canon,'episodes':cases})
    gold=root/'gold.jsonl'
    gold.write_text(''.join(json.dumps(x)+'\n' for x in labels))
    common={'study':cfg['study'],'role':role,'plan_sha256':digest(HERE/'plan.json'),
            'protocol_sha256':digest(HERE/'PROTOCOL_E220.md')}
    source=root/'source.json'
    s=write(source,{**common,'episodes':96,'candidates_per_episode':8,'query_views':480,'true_gpu_b8_batches':960,
                   'width_counts_in_b8_batches':{'96':960},'geometry_lock_sha256':cfg['geometry_lock_sha256'],
                   'checkpoint_selection_sha256':cfg['model']['selection_sha256'],'all_prompt_text_and_answer_ids_roundtrip':True,
                   'every_title_token_path_unique_within_episode':True,'source_constituent_role_only_opened':True,
                   'scorer_e219_opened':False,'tokenizer_sha256':cfg['stack_tokenizer_file_pins']['tokenizer.json'],
                   'label_ids':[362,426],'authorized_reader_e219_sha256':'a'*64,'scorer_e219_sha256':digest(gold),
                   'model_wire_sha256':w,'distinct_tokenized_titles':len(canon),'calibration_release_sha256':dep})
    saved=frozen_checkpoints(cfg)
    receipts={}
    for i,assignment in enumerate(cfg['checkpoints']):
        tag=key(assignment)
        run=root/tag
        run.mkdir()
        a=write(run/'generated-admission.json',{'go':True,'source_receipt_sha256':s,'checkpoint':tag,'role_wire_opened':False,
                  'clock_projection_seconds':100})
        preds=[]
        for q,(pid,slot) in values.items():
            margin=[-1.0]*8
            if slot is not None and i==1:
                margin[slot]=3.0
            preds.append({'query_id':q,'pair_id':pid,'columns_in_source_slot_order':[[[m,0.] for m in margin],[[0.,m] for m in margin]]})
        r=write(run/'private-predictions.json',{**common,'checkpoint':tag,'adapter_sha256':saved[tag]['adapter_sha256'],
                'source_receipt_sha256':s,'wire_sha256':w,'scores':preds})
        tpath=run/'terminal.json'
        t=write(tpath,{**common,'checkpoint':tag,'status':'complete','source_receipt_sha256':s,'wire_sha256':w,
                       'admission_sha256':a,'predictions_sha256':r,'calibration_release_sha256':dep,'scorer_opened':False,
                       'actual_b8_prompts':960,'model_output_reuse':False,'runtime':cfg['runtime'],'peak':{'allocated':12,'reserved':16},
                       'precision':{'matmul_allow_tf32':False,'default_bf16_reduced_precision_reduction':True,'dtype':'BF16','attention':'SDPA'}})
        receipts[tag]={'path':str(tpath),'sha256':t}
    index=root/'index.json'
    write(index,receipts)
    return Namespace(role=role,terminals=index,source=source,wire=wire,gold=gold,output=root/'output.json',
                     source_sha=s,decision=decision,decision_sha=dep), receipts


def fixture(out):
    c=plan()
    with TemporaryDirectory() as d:
        root=Path(d)
        got,_=generated(root/'cal','calibration',c)
        main(got)
        cal=json.loads(got.output.read_bytes())
        selected=key(c['checkpoints'][1])
        require(cal['release_held'] and cal['thresholds'][selected]==2 and
                sum(x=='never' for x in cal['thresholds'].values())==6,'synthetic calibration and tie edge failed')
        case_missing={**cal,'sealed_checkpoint_scores':{a:s for a,s in cal['sealed_checkpoint_scores'].items() if a!=selected}}
        case_zero=json.loads(json.dumps(cal))
        case_zero['calibration_primary_selected'][selected]['once'].update(joint_exact_pair=0,known_exact_owner=0)
        for stem,false_state in (('forged-missing-seal',case_missing),('finite-zero-selected-pair',case_zero)):
            file=root/f'{stem}.json'
            pin=write(file,false_state)
            try:
                verify_release(file,pin,c)
            except ValueError:
                pass
            else:
                raise ValueError('pin-matching forged release accepted')
        run,valid=generated(root/'held','held',c,got.output)
        main(run)
        result=json.loads(run.output.read_bytes())
        require(result['held_metrics_by_checkpoint'][selected]['once']['joint_exact_pair']==96 and
                result['held_metrics_by_checkpoint'][selected]['different_visible_owner_correct']==96 and
                result['paired_primary']['fixed_seeds_conditional'] and
                result['paired_primary']['primary_1x_joint_exact_uncertainty']['point'][-1]>0 and
                not result['paired_primary']['registered_scoped_favorable_kam_effect'],
                'synthetic held scoring, pair bootstrap or seed guard failed')
        broken_dir=root/'tampered.json'
        changed={k:dict(v) for k,v in valid.items()}
        changed[selected]['sha256']='f'*64
        write(broken_dir,changed)
        run.terminals=broken_dir
        run.gold=Path(d)/'never-open-this-missing-scorer'
        try:
            main(run)
        except ValueError:
            pass
        else:
            raise ValueError('tampered terminal read a scorer before failing')
        wrong,index=generated(root/'wrong-checkpoint','calibration',c)
        meta=Path(index[selected]['path'])
        results=meta.parent/'private-predictions.json'
        pred=json.loads(results.read_bytes())
        pred['adapter_sha256']=stamp('generated-wrong-adapter')
        results.unlink()
        word=write(results,pred)
        terminal=json.loads(meta.read_bytes())
        terminal['predictions_sha256']=word
        meta.unlink()
        index[selected]['sha256']=write(meta,terminal)
        wrong.terminals=root/'adapter-swap-index.json'
        write(wrong.terminals,index)
        wrong.gold=root/'adapter-swap-labels-must-stay-closed.jsonl'
        try:
            main(wrong)
        except ValueError as err:
            require('wrong role or checkpoint' in str(err),'sealed wrong-adapter failure came from the wrong guard')
        else:
            raise ValueError('pin-matching wrong adapter reached the scorer')
    print(write(out,{'generated_only':True,'verified_seven_fake_score_seals_per_role':True,
                     'tampered_score_stopped_before_missing_scorer':True,'validated_scoped_calibration_edge_and_release':True,
                     'pin_matching_missing_seal_release_rejected':True,'finite_zero_joint_rejected':True,
                     'repinned_wrong_adapter_stopped_before_missing_scorer':True,
                     'paired_bootstrap_and_fixed_seed_guard':True,'calibration_corpus_or_held_source_opened':False},sync=True))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();fixture(a.out)

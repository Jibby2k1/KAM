"""Matched MASH-QA fit/tune selection and independent blind ranking."""
from argparse import ArgumentParser
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from custody_e451 import (E441_STAGE, E448_CAPACITY, E450_STAGE, HELD, HERE, PROTOCOL, RANK_STUDY,
                          TRAIN, digest, ensure_dir, fit0, handoff, io, model0, need, rank0, read_numeric, safe)


SCHEDULE=replace(fit0.SCHEDULE,seeds=(451013,451031,451043,451057,451069))
MANIFEST='E451_STAGE.sha256'
FILES={'PROSPECTIVE_E451.md','custody_e451.py','lexical_e451.py','rank_e451.py','grade_e451.py',
       'fixture_e451.py','GENERATED_E451.safe.json','README.md'}
PARENT_FILES=rank0.STAGE_FILES|{'E441_STAGE.sha256'}
PIN_FIELDS={'token_receipt_sha256','encoding_receipt_sha256','lexical_receipt_sha256','tokens_sha256',
            'features_sha256','lexical_scores_sha256','source_safe_sha256','blind_input_sha256'}


def verify_source(want):
    wire=(HERE/MANIFEST).read_bytes()
    need(io.pin(want) and digest(wire)==want,'e451-locked-stage-pin')
    exact=FILES|{'e441-verified/'+x for x in PARENT_FILES}
    seen=set()
    for line in wire.decode('ascii').splitlines():
        pin,name=line.split(maxsplit=1)
        source=HERE/name
        need(name in exact and name not in seen and source.resolve()==source and digest(source.read_bytes())==pin,
             'e451-exact-stage-source-members')
        seen.add(name)
    need(seen==exact and digest((HERE/'PROSPECTIVE_E451.md').read_bytes())==PROTOCOL,'e451-exact-preregistration')


def write_selection(a,fit,tune,notes,states,elapsed,schedule=SCHEDULE):
    expected=[(kind,seed) for kind in fit0.FITTED for seed in schedule.seeds]
    need(list(states)==expected and set(fit.groups).isdisjoint(tune.groups),'e451-fit-tune-exact-disjoint-matching')
    io.fresh_owner(a.output)
    model_dir=a.output/'checkpoints'
    model_dir.mkdir(mode=0o700)
    checkpoints=[]
    for (arm,seed),weights in states.items():
        name=rank0.state_name(arm,seed)
        pin=io.write_new(model_dir/name,rank0.numeric_archive(weights))
        checkpoints.append({'arm':arm,'seed':seed,'filename':name,'sha256':pin})
    report={'study':RANK_STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,'e450_stage_sha256':a.e450_stage_sha256,
            'e450_handoff_sha256':a.handoff_sha256,'e448_source_capacity_sha256':E448_CAPACITY,'device_type':a.device,
            'fit_application_s':elapsed,'native_development_or_test_opened':False,
            'fit_and_tuning_artifacts':{'fit':fit.pins,'tuning':tune.pins},'checkpoints':checkpoints,**notes}
    return io.write_new(a.output/'selection.safe.json',io.encode(report))


def selected(a,source,selection,expect,*,with_weights,schedule=SCHEDULE):
    folder=selection
    ensure_dir(folder,{'selection.safe.json','checkpoints'})
    rec=safe(folder/'selection.safe.json',expect)
    need(rec['study']==RANK_STUDY and rec['protocol_sha256']==PROTOCOL and rec['stage_sha256']==a.stage_sha256
         and rec['e450_stage_sha256']==a.e450_stage_sha256==E450_STAGE
         and rec['e450_handoff_sha256']==a.handoff_sha256 and rec['e448_source_capacity_sha256']==E448_CAPACITY
         and rec['native_development_or_test_opened'] is False,'e451-sealed-E450-train-only-selection')
    arithmetic={**rec,'study':rank0.RANK_STUDY,'protocol_sha256':rank0.PROTOCOL,'stage_sha256':E441_STAGE,
                'e437_handoff_sha256':rec['e450_handoff_sha256']}
    rank0.validate_selection(arithmetic,source,a.handoff_sha256,E441_STAGE,schedule)
    expect_names={r['filename'] for r in rec['checkpoints']}
    model_files=folder/'checkpoints'
    ensure_dir(model_files,expect_names)
    restored={}
    if with_weights:
        for r in rec['checkpoints']:
            ground=model0.model_arrays(r['arm'],r['seed'],schedule)
            raw=io.read_bytes(model_files/r['filename'],r['sha256'],2*1024**2)
            with np.load(BytesIO(raw),allow_pickle=False) as file:
                need(len(file.files)==len(ground) and set(file.files)==set(ground),'e451-original-model-state-array-roster')
                state={k:file[k] for k in file.files}
            need(all(x.shape==ground[k].shape and x.dtype==ground[k].dtype and np.isfinite(x).all()
                     for k,x in state.items()),'e451-original-model-state-type-and-geometry')
            restored[r['arm'],r['seed']]=state
    return rec,restored


def write_rank(a,panel,scores,ranks,elapsed,schedule=SCHEDULE):
    same=rank0.verify_rank_inventories(scores,panel,schedule)
    io.fresh_owner(a.output)
    numeric=rank0.numeric_archive({'scores':scores,'ranked_ordinals':ranks,'candidate_indptr':panel.offsets})
    pin=io.write_new(a.output/'ranking.private.npz',numeric)
    out={'study':RANK_STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,'e450_handoff_sha256':a.handoff_sha256,
         'e450_stage_sha256':a.e450_stage_sha256,'selection_sha256':a.selection_sha256,'e448_source_capacity_sha256':E448_CAPACITY,
         'role':panel.scope.role,'rows':panel.scope.questions,'candidates':len(panel.kref),'score_data_sha256':pin,
         'blind_artifacts':panel.pins,'arms':fit0.arms(schedule),'native_gold_opened':False,
         'same_query_token_twin_count':same,'query_blind_bit_exact':True,'device_type':a.device,'rank_application_s':elapsed}
    return io.write_new(a.output/'rank.safe.json',io.encode(out))


def shared(p):
    for f in ('handoff','output'):
        p.add_argument('--'+f,required=True,type=Path)
    for f in ('handoff-sha256','e450-stage-sha256','stage-sha256'):
        p.add_argument('--'+f,required=True)


def main():
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='mode',required=True)
    f,r=sub.add_parser('fit'),sub.add_parser('rank')
    for p in (f,r):
        shared(p)
        p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    for role in TRAIN:
        rank0.flags(f,role,True)
    rank0.flags(r,'target',False)
    r.add_argument('--role',choices=tuple(HELD),required=True)
    r.add_argument('--selection',type=Path,required=True)
    r.add_argument('--selection-sha256',required=True)
    a=cli.parse_args()
    try:
        verify_source(a.stage_sha256)
        source=handoff(a.handoff,a.handoff_sha256,a.e450_stage_sha256)
        if a.device=='cuda':
            need(torch.cuda.is_available() and torch.cuda.device_count()==1,'e451-one-approved-visible-GPU')
        begin=perf_counter()
        if a.mode=='fit':
            fit,_=read_numeric('fit',rank0.options(a,'fit',True),source,a.handoff_sha256)
            tune,lx=read_numeric('tuning',rank0.options(a,'tuning',True),source,a.handoff_sha256)
            notes,states=fit0.fit_models(fit,tune,lx,a.device,SCHEDULE)
            result=write_selection(a,fit,tune,notes,states,perf_counter()-begin)
        else:
            previous,states=selected(a,source,a.selection,a.selection_sha256,with_weights=True)
            need(previous['device_type']==a.device,'e451-same-fit-and-rank-device-type')
            panel,lx=read_numeric(a.role,rank0.options(a,'target',False),source,a.handoff_sha256)
            scores,ranks=fit0.score(panel,lx,previous,states,a.device,SCHEDULE)
            result=write_rank(a,panel,scores,ranks,perf_counter()-begin)
        print(result)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,OverflowError) as err:
        msg=str(err)
        raise SystemExit(msg if msg.startswith('e451-') else 'e451-fit-or-rank-custody') from None


if __name__=='__main__':
    main()

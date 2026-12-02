"""Private fit, conditional blind rank, and seal verification for E446."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
import torch

from convex_e446 import DIMS, EVALUATIONS, GAP, RIDGES, Ragged, solve, spectrum


HERE=Path(__file__).resolve().parent
PROTOCOL='a8ef2f4f1d62842613cbd3d108d1f538e5c247c48ea8843467b2c5ea777d403a'
E441_STAGE='efb609e4a5fce5ae270e2d31fcd740113fe19f1f3b8d07cd15a5cb73117f262c'
STUDY='kam-multirc-convex-ranking-e446-v1'
MANIFEST='E446_STAGE.sha256'
FILES={'PROSPECTIVE_E446.md','convex_e446.py','stage_e446.py','grade_e446.py','fixture_e446.py',
       'GENERATED_E446.safe.json','README.md'}
PARENT_FILES={'E441_STAGE.sha256','GENERATED_E441.safe.json','PROSPECTIVE_E441.md','README.md',
              'custody_e441.py','e424_features.py','e424_io.py','e424_model.py','export_finqa_role_labels.py',
              'fixture_e441.py','grade_e441.py','lexical_e441.py','model_e441.py','rank_stage_e441.py'}


def need(x,code):
    if not x:
        raise ValueError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def parent_modules():
    vendor=HERE/'e441-verified'
    need(vendor.resolve()==vendor and digest((vendor/'E441_STAGE.sha256').read_bytes())==E441_STAGE,
         'e446-exact-inherited-source-location')
    for line in (vendor/'E441_STAGE.sha256').read_text().splitlines():
        want,name=line.split(maxsplit=1)
        path=vendor/name
        need(name in PARENT_FILES and path.resolve()==path and digest(path.read_bytes())==want,
             'e446-exact-inherited-source-digest')
    sys.path.insert(0,str(vendor))
    try:
        names=('rank_stage_e441','grade_e441','custody_e441','e424_io','e424_model','model_e441')
        modules=tuple(import_module(name) for name in names)
        need(all(Path(m.__file__).resolve()==vendor/(m.__name__+'.py') for m in modules),
             'e446-exact-inherited-module-imports')
    finally:
        sys.path.remove(str(vendor))
    modules[0].verify_stage(E441_STAGE)
    return modules


def verify_stage(wanted):
    raw=(HERE/MANIFEST).read_bytes()
    need(digest(raw)==wanted,'e446-stage-manifest-pin')
    expected=FILES|{'e441-verified/'+name for name in PARENT_FILES}
    seen=set()
    for line in raw.decode('ascii').splitlines():
        want,name=line.split(maxsplit=1)
        p=HERE/name
        need(name in expected and name not in seen and p.resolve()==p and digest(p.read_bytes())==want,
             'e446-stage-source-roster-and-hash')
        seen.add(name)
    need(seen==expected and digest((HERE/'PROSPECTIVE_E446.md').read_bytes())==PROTOCOL,
         'e446-exact-registered-prospective')


def bounds(parent,spec,handoff_sha,args):
    p,g,c,io,m,e=parent
    s=c.safe(args.e441_selection,args.e441_selection_sha256)
    p.validate_selection(s,spec,handoff_sha,E441_STAGE)
    need(s['device_type']=='cpu','e446-matched-original-cpu-rank-anchor')
    return s


def anchor(corpus,parent):
    _,_,_,_,m,e=parent
    m.torch_policy()
    return m.score_panel(m.Ranker(m.FROZEN,0,e.SCHEDULE,'cpu'),m.Panel(corpus,'cpu'),e.SCHEDULE.batch).astype(np.float64)


def arch(name,seed):
    return f'{name}-{seed}.npy'


def expected_arms(parent):
    return [{'arm':'full_true','seed':0},*({'arm':'full_permuted','seed':s} for s in parent[-1].SCHEDULE.seeds)]


def choose(trials):
    return min(trials,key=lambda z:(-z['tune']['map'],-z['tune']['complete5'],z['tune']['positive_nll'],-z['ridge']))


def fit_models(fit_panel,tune_panel,parent,ancestor,ridges=RIDGES,solver=solve):
    p,g,c,io,m,e=parent
    fit=Ragged(fit_panel,anchor(fit_panel,parent))
    tune=Ragged(tune_panel,anchor(tune_panel,parent))
    states={}
    grid=[]
    for reg in ridges:
        w,summary=solver(fit,fit_panel.supports,reg)
        outcome=e.row_metrics(tune_panel,tune.logits(w))
        grid.append({**summary,'tune':outcome})
        states[reg]=w
    selection=choose(grid)
    if not all(rec['certificate_passed'] for rec in grid):
        return {'selected_ridge':selection['ridge'],'true_grid':grid,'matched_null_grid':[],
                'fit_certificate_admits_assessment':False},{}
    weights={('full_true',0):states[selection['ridge']]}
    controls=[]
    for audit in ancestor['null_position_bin_counts']:
        seed=audit['seed']
        labels,count=e.matched_null(fit_panel,seed)
        need(count==audit,'e446-original-E441-null-support-assignment-exact-replay')
        w,summary=solver(fit,labels,selection['ridge'])
        controls.append({**summary,'seed':seed,'label_assignment_sha256':count['assignment_sha256']})
        weights['full_permuted',seed]=w
    admit=all(z['certificate_passed'] for z in controls)
    return {'selected_ridge':selection['ridge'],'true_grid':grid,'matched_null_grid':controls,
            'fit_certificate_admits_assessment':admit},weights if admit else {}


def np_archive(array):
    wire=BytesIO()
    np.save(wire,array,allow_pickle=False)
    return wire.getvalue()


def save_fit(args,data,weights,fit,tune,parent,elapsed):
    _,_,_,io,_,_=parent
    path=args.output
    io.fresh_owner(path)
    summaries=[]
    if weights:
        dest=path/'weights'
        dest.mkdir(mode=0o700)
        for (name,seed),w in weights.items():
            filename=arch(name,seed)
            summaries.append({'arm':name,'seed':seed,'filename':filename,
                              'sha256':io.write_new(dest/filename,np_archive(w)),'spectrum':spectrum(w)})
    receipt={'study':STUDY,'role':'train-fit-tune','protocol_sha256':PROTOCOL,'stage_sha256':args.stage_sha256,
             'e441_selection_sha256':args.e441_selection_sha256,'e437_handoff_sha256':args.handoff_sha256,
             'held_inputs_or_support_opened':False,'states':summaries,'train_inputs':{'fit':fit.pins,'tuning':tune.pins},
             'cpu_runtime':{'numpy':np.__version__,'scipy':scipy.__version__,'torch':str(torch.__version__)},
             'application_s':elapsed,**data}
    return io.write_new(path/'selection.safe.json',io.encode(receipt))


def numerical_certificate(d):
    nums=('ridge','objective_initial','objective_final','unpenalized_fit_nll','ridge_penalty','gradient_norm','gap_bound_nats')
    need(all(type(d[k]) in (int,float) and math.isfinite(d[k]) and d[k]>=0 for k in nums)
         and d['ridge'] in RIDGES and d['objective_final']<=d['objective_initial']+1e-12
         and math.isclose(d['gradient_norm']**2/(2*d['ridge']),d['gap_bound_nats'],abs_tol=2e-15)
         and math.isclose(d['unpenalized_fit_nll']+d['ridge_penalty'],d['objective_final'],abs_tol=2e-15)
         and d['gap_bound_nats']<=GAP and d['certificate_passed'] is True
         and d['separate_certificate_evaluations']==1 and d['fixed_evaluation_cap']==EVALUATIONS
         and 0<d['objective_gradient_evaluations']<=EVALUATIONS,'e446-arm-ridge-gap-and-resource-certificate')


def approved_fit(args,ancestor,parent,*,matrices=True):
    p,g,c,io,m,e=parent
    folder=args.selection
    c.ensure_dir(folder,{'selection.safe.json','weights'})
    x=c.safe(folder/'selection.safe.json',args.selection_sha256)
    need(x['study']==STUDY and x['role']=='train-fit-tune' and x['protocol_sha256']==PROTOCOL
         and x['stage_sha256']==args.stage_sha256 and x['e441_selection_sha256']==args.e441_selection_sha256
         and x['e437_handoff_sha256']==args.handoff_sha256 and x['fit_certificate_admits_assessment'] is True
         and x['held_inputs_or_support_opened'] is False and x['train_inputs']==ancestor['fit_and_tuning_artifacts'],
         'e446-exact-conditional-source-selection')
    need([d['ridge'] for d in x['true_grid']]==list(RIDGES)
         and all(p.metrics_valid(d['tune']) for d in x['true_grid'])
         and x['selected_ridge']==choose(x['true_grid'])['ridge'],'e446-replay-only-train-derived-tuning-choice')
    for d in x['true_grid']:
        numerical_certificate(d)
    for d,audit in zip(x['matched_null_grid'],ancestor['null_position_bin_counts'],strict=True):
        need(d['seed']==audit['seed'] and d['label_assignment_sha256']==audit['assignment_sha256']
             and d['ridge']==x['selected_ridge'],'e446-ranked-null-exact-parent-seed-coordinate')
        numerical_certificate(d)
    names=expected_arms(parent)
    wanted={arch(e['arm'],e['seed']) for e in names}
    need(len(x['states'])==len(names),'e446-full-selected-matrix-roster')
    c.ensure_dir(folder/'weights',wanted)
    states=[]
    for rec,e in zip(x['states'],names,strict=True):
        filename=arch(e['arm'],e['seed'])
        need(all(rec[k]==v for k,v in e.items()) and rec['filename']==filename and io.pin(rec['sha256']),
             'e446-exact-selected-matrix-coordinate')
        if matrices:
            w=np.load(BytesIO(io.read_bytes(folder/'weights'/filename,rec['sha256'],3*1024**2)),allow_pickle=False)
            need(w.shape==(DIMS,DIMS) and w.dtype==np.float64 and np.isfinite(w).all(),
                 'e446-certified-full-shared-coefficient-table')
            states.append(w)
    return x,states


def old_open(args,role,opts,spec,ancestor,parent):
    p,g,c,io,m,e=parent
    return g.open_rated(role,{'rank':opts['parent_rank'],'rank_sha256':opts['parent_rank_sha256'],
                             'tokens':opts['tokens']},spec,args.handoff_sha256,E441_STAGE,ancestor,args.e441_selection_sha256)


def stable_rank(arrays,offsets,parent):
    m=parent[-2]
    return np.stack([m.stable_ranks(seq,offsets) for seq in arrays])


def sealed_rank(role,args,spec,ancestor,parent):
    p,g,c,io,m,e=parent
    selected,weights=approved_fit(args,ancestor,parent)
    opts=p.options(args,'target',False)
    rated=old_open(args,role,{**opts,'parent_rank':args.parent_rank,'parent_rank_sha256':args.parent_rank_sha256},spec,ancestor,parent)
    corpus,_=p.read_numeric(role,opts,spec,args.handoff_sha256)
    anchor_=anchor(corpus,parent)
    need(corpus.pins==rated.rank['blind_artifacts'] and np.array_equal(corpus.offsets,rated.offsets)
         and np.array_equal(anchor_.view(np.uint64),rated.scores[0].view(np.uint64)),
         'e446-original-frozen-cosine-exact-bit-replay')
    panel=Ragged(corpus,anchor_)
    proposed=np.stack([panel.logits(w) for w in weights])
    ranks=stable_rank(proposed,corpus.offsets,parent)
    need(proposed.shape==ranks.shape==(len(expected_arms(parent)),len(corpus.kref)),
         'e446-complete-candidate-score-roster')
    io.fresh_owner(args.output)
    wire=p.numeric_archive({'scores':proposed,'ranked_ordinals':ranks,'candidate_indptr':corpus.offsets})
    numeric_pin=io.write_new(args.output/'ranking.private.npz',wire)
    receipt={'study':STUDY,'role':role,'protocol_sha256':PROTOCOL,'stage_sha256':args.stage_sha256,
             'selection_sha256':args.selection_sha256,'e441_selection_sha256':args.e441_selection_sha256,
             'e441_rank_receipt_sha256':args.parent_rank_sha256,'e437_handoff_sha256':args.handoff_sha256,
             'candidate_occurrences':len(corpus.kref),'endpoints':corpus.scope.questions,'original_frozen_cosine_bitwise':True,
             'inherited_role_pins':corpus.pins,'states':expected_arms(parent),'score_data_sha256':numeric_pin,
             'no_gold_opened':True}
    return io.write_new(args.output/'rank.safe.json',io.encode(receipt))


def common(p):
    for x in ('handoff','e441-selection','output'):
        p.add_argument('--'+x,type=Path,required=True)
    for x in ('handoff-sha256','stage-sha256','e441-selection-sha256'):
        p.add_argument('--'+x,required=True)


def main():
    parent=parent_modules()
    p,g,c,io,m,e=parent
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='mode',required=True)
    fit,rank=sub.add_parser('fit'),sub.add_parser('rank')
    for command in (fit,rank):
        common(command)
    for role in ('fit','tuning'):
        p.flags(fit,role,True)
    p.flags(rank,'target',False)
    rank.add_argument('--role',choices=sorted(c.HELD),required=True)
    for x in ('selection','parent-rank'):
        rank.add_argument('--'+x,type=Path,required=True)
        rank.add_argument('--'+x+'-sha256',required=True)
    args=cli.parse_args()
    try:
        verify_stage(args.stage_sha256)
        spec=c.handoff(args.handoff,args.handoff_sha256)
        ancestor=bounds(parent,spec,args.handoff_sha256,args)
        if args.mode=='fit':
            begin=perf_counter()
            fit,_=p.read_numeric('fit',p.options(args,'fit',True),spec,args.handoff_sha256)
            tune,_=p.read_numeric('tuning',p.options(args,'tuning',True),spec,args.handoff_sha256)
            need({'fit':fit.pins,'tuning':tune.pins}==ancestor['fit_and_tuning_artifacts']
                 and set(fit.groups).isdisjoint(tune.groups),'e446-unchanged-E441-fit-tune-input-lane')
            outcome,weights=fit_models(fit,tune,parent,ancestor)
            result=save_fit(args,outcome,weights,fit,tune,parent,perf_counter()-begin)
        else:
            result=sealed_rank(args.role,args,spec,ancestor,parent)
        print(result)
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RuntimeError) as err:
        safe=str(err)
        raise SystemExit(safe if safe.startswith('e446-') else 'e446-source-custody-fit-or-rank') from None


if __name__=='__main__':
    main()

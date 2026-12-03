"""Owner-local E668 fit and independently sealed native-blind rank entry points."""

import argparse
from hashlib import sha256
from importlib import import_module
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
from zipfile import ZipFile

# Keep exact numeric work reproducible. FrozenE5 separately sets its pinned Torch CPU threads.
for var in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'

import numpy as np

import ranker_e668 as rank

HERE=Path(__file__).resolve().parent
STUDY='kam-e668-imtqa-native-learning-ranker-v1'
SOURCE_STUDY='kam-e668-imtqa-native-learning-projection-v1'
PROTOCOL='84bedd690112f1233bcbc0731832fe1da28f7cd6ca10bb41e73c720957d3ef55'
SOURCE='33375de13057ec97062ee7eefccc0e2b52e7a138dac4d8a3ae13c32a96801e6c'
E665='6812e86bcf27282e4e1aa0cdc9e065b65808bed2115bef3fef7467f1f7be63'
# Exact authoritative E665 stage, including independent parent verification in its loader.
E665='6812e86bcf27282e4e1aa0cdc9e065b65808bed2115bef3fef7467f1f7a3656f'
SCORING='e665-fsum-cosine-plus-fsum-diagonal-fp64-v1'
SOURCE_GEOMETRY={'fit':(119,248,10082,124),'tune':(34,68,2350,34),'assessment':(74,152,6706,None)}
FITS='fit.private.npz'
FIT_LOCK='fit.lock.safe.json'
SCORES='scores.private.npz'
RANK_LOCK='rank.safe.json'
MAX_LOCK=131072
MAX_STATE=262144
MAX_SCORES=524288
FIELDS_FIT={'study','status','protocol_sha256','ranker_stage_sha256','source_stage_sha256',
            'e665_stage_sha256','role_receipt_sha256','role_candidates_sha256','feature_receipts',
            'fit_report','tune_report','fit_state','score_arms','assessment_roles_opened','held_owner_key_opened'}
CORE_FILES={'run_e668.py','ranker_e668.py','interval_e668.py','PROSPECTIVE_E668.md'}
need=rank.need


def pin(x):
    return type(x) is str and re.fullmatch(r'[0-9a-f]{64}',x) is not None


def read(path,cap,*,private=True,digest=None):
    need(path.is_absolute() and path.parent.resolve(strict=True)==path.parent,'canonical-bounded-artifact-path')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as stream:
        a=os.fstat(stream.fileno())
        need(stat.S_ISREG(a.st_mode) and 0<a.st_size<=cap and
             (not private or (stat.S_IMODE(a.st_mode)==0o600 and a.st_uid==os.geteuid())),
             'bounded-owner-local-artifact')
        data=stream.read(cap+1)
        b=os.fstat(stream.fileno())
    need(len(data)==a.st_size==b.st_size and a.st_mtime_ns==b.st_mtime_ns and
         (digest is None or pin(digest) and sha256(data).hexdigest()==digest),
         'durable-exact-artifact-replay')
    return data


def write(path,raw):
    with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600),'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return {'file':path.name,'bytes':len(raw),'sha256':sha256(raw).hexdigest()}


def wire(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')


def unique_json(raw):
    def keys(pairs):
        out={}
        for k,v in pairs:
            need(k not in out,'exact-simple-json-key-roster')
            out[k]=v
        return out
    return json.loads(raw,object_pairs_hook=keys)


def manifest(root,name,digest,required):
    raw=read(root/name,16384,private=False,digest=digest)
    seen={}
    for line in raw.decode('ascii').splitlines():
        h,p=line.split('  ',1)
        lex=Path(p)
        need(pin(h) and not lex.is_absolute() and lex.as_posix()==p and '..' not in lex.parts
             and p not in seen,'closed-canonical-source-manifest-member')
        read(root/lex,524288,private=False,digest=h)
        seen[p]=h
    need(required<=seen.keys(),'required-assembled-source-roster')
    return seen


def validate_stage(stage_sha):
    need(manifest(HERE,'E668_RANKER_STAGE.sha256',stage_sha,CORE_FILES)['PROSPECTIVE_E668.md']==PROTOCOL,
         'unchanged-frozen-protocol-bytes')


def import_inputs(source,e665):
    manifest(source,'E668_SOURCE_STAGE.sha256',SOURCE,{'project_e668.py','SOURCE_LOCK_E668.json'})
    manifest(e665,'E665_STAGE.sha256',E665,{'source_e665.py','rank_e665.py','SOURCE_LOCK_E665.json'})
    sys.path.insert(0,str(e665))
    parent=import_module('rank_e665')
    sys.path.insert(0,str(source))
    projection=import_module('project_e668')
    need(Path(projection.__file__).resolve()==(source/'project_e668.py')
         and Path(parent.__file__).resolve()==(e665/'rank_e665.py')
         and Path(parent.s.__file__).resolve()==(e665/'source_e665.py')
         and projection.STUDY==SOURCE_STUDY,'exact-source-and-encoder-module-origin')
    lock=parent.s.selected_stage(E665)['encoder']
    need(lock['dimension']==384 and lock['revision']=='fd1525a9fd15316a2d503bf26ab031a61d056e98',
         'registered-frozen-e665-revision')
    return projection,parent,lock


def check_role(module,path,receipt_sha,role):
    receipt,pack,supervised=module.load_worker(path,receipt_sha,role=role,source_stage_sha256=SOURCE,
                                               protocol_sha256=PROTOCOL)
    expected=dict(zip(('banks','requests','candidate_occurrences','gadgets'),SOURCE_GEOMETRY[role],strict=True))
    need(receipt['geometry']==expected and receipt['study']==SOURCE_STUDY and receipt['e665_stage_sha256']==E665
         and receipt['role']==role and receipt['owner_key_in_worker'] is False and receipt['held_truth_in_worker'] is False
         and (supervised is None)==(role=='assessment'),'complete-authorized-project-role-before-encoding')
    return receipt,pack,supervised


def feature_receipt(engine,lock,fin,counts,canary):
    need(canary=={'fixed_shape_repeat_exact':True,'duplicate_token_row_exact':True,
                  'distinct_generated_row_differs':True},'exact-inherited-e665-generated-canaries')
    encoder={k:lock[k] for k in ('repository','revision','dimension','cpu_threads','batch_size','padded_widths')}
    encoder.update(assets=engine.assets,packages=engine.versions,canary=canary)
    return counts | {'encoder':encoder,'candidate_indptr_sha256':rank.numeric_pin(fin.indptr),
                     'atom_ref_sha256':rank.numeric_pin(fin.atoms),'base_sha256':rank.numeric_pin(fin.base),
                     'numeric_features_sha256':rank.numeric_pin(fin.features)}


def encode_role(data,engine,lock,canary):
    fin,counts=rank.embeddings_from_e665(data,engine)
    receipt=feature_receipt(engine,lock,fin,counts,canary)
    return fin,receipt


def same_edges(source,pack,truth,edges):
    inherited=source.supervision_edges(pack,truth)
    need(set(inherited)==set(edges) and all(np.array_equal(x,np.array(inherited[k],dtype='<i8'))
                                          for k,x in edges.items()),'independent-native-edge-order-replay')


def new_output(path):
    need(path.is_absolute() and path.parent.resolve(strict=True)==path.parent and
         stat.S_IMODE(path.parent.stat().st_mode)==0o700 and path.parent.stat().st_uid==os.geteuid(),
         'owner-only-output-parent-directory')
    path.mkdir(mode=0o700)


def common(stage):
    return {'study':STUDY,'protocol_sha256':PROTOCOL,'ranker_stage_sha256':stage,
            'source_stage_sha256':SOURCE,'e665_stage_sha256':E665}


def packed(arrays,cap):
    buffer=io.BytesIO()
    np.savez(buffer,**arrays)
    b=buffer.getvalue()
    need(0<len(b)<=cap,'bounded-exact-numeric-package-size')
    return b


def fit_stage(args,module,e665,lock):
    # This entry point has no assessment path argument and never loads an assessment role.
    fit_receipt,fit_pack,fit_truth=check_role(module,args.fit_worker,args.fit_role_receipt_sha256,'fit')
    tune_receipt,tune_pack,tune_truth=check_role(module,args.tune_worker,args.tune_role_receipt_sha256,'tune')
    fit_edges,_=rank.expansion(fit_pack,fit_truth)
    tune_edges,tune_endpoints=rank.expansion(tune_pack,tune_truth)
    same_edges(module,fit_pack,fit_truth,fit_edges)
    same_edges(module,tune_pack,tune_truth,tune_edges)
    engine=e665.FrozenE5(args.assets,lock)
    canary=engine.canary()
    fit_numeric,fit_features=encode_role(fit_pack,engine,lock,canary)
    selected=rank.fit(fit_numeric,fit_edges)
    need(fit_features['queries']==SOURCE_GEOMETRY['fit'][1] and
         fit_features['candidate_occurrences']==SOURCE_GEOMETRY['fit'][2],'exact-fit-geometry-after-encoding')
    tune=None
    tune_features=None
    state=None
    if selected.report['admitted']:
        tune_numeric,tune_features=encode_role(tune_pack,engine,lock,canary)
        need(tune_features['queries']==SOURCE_GEOMETRY['tune'][1] and
             tune_features['candidate_occurrences']==SOURCE_GEOMETRY['tune'][2],
             'exact-tune-geometry-after-encoding')
        tune=rank.tune_diagnostics(tune_numeric,selected,tune_edges,tune_endpoints)
        need(tune['technical_pass'] is True and tune['selection_performed'] is False,
             'no-tune-selected-checkpoint')
        raw=packed({'basis':selected.chart.basis,'u':selected.u,'w':selected.w},MAX_STATE)
        state=write(args.output/FITS,raw)
    safe=common(args.stage_sha256)|{
        'status':'fit-tune-locked' if state is not None else 'fit-admission-closed',
        'role_receipt_sha256':{'fit':args.fit_role_receipt_sha256,'tune':args.tune_role_receipt_sha256},
        'role_candidates_sha256':{'fit':fit_receipt['candidates']['sha256'],'tune':tune_receipt['candidates']['sha256']},
        'feature_receipts':{'fit':fit_features,'tune':tune_features},'fit_report':selected.report,
        'tune_report':tune,'fit_state':state,'score_arms':list(rank.SCORE_ARMS),
        'assessment_roles_opened':False,'held_owner_key_opened':False}
    return write(args.output/FIT_LOCK,wire(safe))


def read_fit(root,expected,stage_sha):
    need({x.name for x in root.iterdir()}=={FIT_LOCK,FITS},'closed-admitted-fit-output-directory')
    lock=unique_json(read(root/FIT_LOCK,MAX_LOCK,digest=expected))
    need(type(lock) is dict and set(lock)==FIELDS_FIT and
         all(lock[k]==v for k,v in (common(stage_sha)|{
            'status':'fit-tune-locked','score_arms':list(rank.SCORE_ARMS),
            'assessment_roles_opened':False,'held_owner_key_opened':False}).items()),'exact-earlier-fit-tune-admission')
    need(all(set(lock[key])=={'fit','tune'} and all(pin(x) for x in lock[key].values())
             for key in ('role_receipt_sha256','role_candidates_sha256')) and
         lock['fit_report']['admitted'] is True and lock['tune_report']['technical_pass'] is True
         and lock['tune_report']['selection_performed'] is False and
         lock['fit_report']['iterations_each']==rank.ITERATIONS,
         'verified-fit-tune-admit-with-no-assessment')
    report=lock['fit_report']
    need(report['pairwise_realized_fit_rms_qualified'] is True and
         type(report['pairwise_realized_fit_rms_relative_spread_upper']) is float and
         0<=report['pairwise_realized_fit_rms_relative_spread_upper']<=rank.BOUNDARY_REL and
         set(report['arms'])==set(rank.ARMS) and all(
             env['feasible_exact_against_radius_lower'] is True and env['boundary_qualified'] is True
             and env['realized_centered_fit_rms_matches_radius'] is True and env['gap_qualified'] is True
             and type(env['certified_loss_gap_upper']) is float and 0<=env['certified_loss_gap_upper']<=rank.GAP
             for env in report['arms'].values()),'exact-earlier-fit-certificates-in-scope')
    state=lock['fit_state']
    need(type(state) is dict and set(state)=={'file','bytes','sha256'} and state['file']==FITS
         and pin(state['sha256']) and type(state['bytes']) is int and 0<state['bytes']<=MAX_STATE,
         'exact-private-numeric-fit-state-claim')
    raw=read(root/FITS,state['bytes'],digest=state['sha256'])
    need(len(raw)==state['bytes'],'complete-sealed-fit-state-byte-count')
    with ZipFile(io.BytesIO(raw)) as z:
        need(z.namelist()==['basis.npy','u.npy','w.npy'] and
             all(i.file_size==i.compress_size and 0<i.file_size<=MAX_STATE for i in z.infolist()),
             'bounded-canonical-fit-array-roster')
    width=lock['fit_report']['chart']['chart_width']
    need(type(width) is int and 1<=width<=64,'verified-locked-chart-width')
    shapes=((384,width),(3,width),(3,384))
    with np.load(io.BytesIO(raw),allow_pickle=False) as packet:
        basis,u,w=(packet[x] for x in ('basis','u','w'))
    need(all(v.shape==shape and v.dtype==np.dtype('<f8') and np.isfinite(v).all()
             for v,shape in zip((basis,u,w),shapes,strict=True)),'sealed-finite-fit-state-array-shapes')
    chart=rank.Chart(basis,tuple(lock['fit_report']['chart']['fit_radius']),lock['fit_report']['chart'])
    return lock,rank.Solution(chart,u,w,lock['fit_report'])


def assessment_stage(args,module,e665,lock):
    # Load and authenticate the complete prior fit BEFORE accessing the held worker path.
    fit_lock,selected=read_fit(args.fit_dir,args.fit_lock_sha256,args.stage_sha256)
    assessment,payload,none=check_role(module,args.assessment_worker,args.assessment_role_receipt_sha256,'assessment')
    need(none is None and args.assessment_role_receipt_sha256 not in fit_lock['role_receipt_sha256'].values()
         and assessment['candidates']['sha256'] not in fit_lock['role_candidates_sha256'].values(),
         'no-supervision-or-role-reuse-in-blind-held-reader')
    engine=e665.FrozenE5(args.assets,lock)
    features,feature=encode_role(payload,engine,lock,engine.canary())
    need(feature['encoder']==fit_lock['feature_receipts']['fit']['encoder']==
         fit_lock['feature_receipts']['tune']['encoder'],'exact-frozen-e665-weight-and-runtime-replay')
    values=rank.blind_rank(features,selected)
    need(values['scores'].shape==(4,6706) and len(values['candidate_indptr'])==153,
         'all-152-assessment-requests-complete')
    compact=write(args.output/SCORES,packed(values,MAX_SCORES))
    safe=common(args.stage_sha256)|{
        'status':'complete-keyless-assessment','fit_lock_sha256':args.fit_lock_sha256,
        'assessment_role_receipt_sha256':args.assessment_role_receipt_sha256,
        'assessment_candidates_sha256':assessment['candidates']['sha256'],
        'assessment_authorization_sha256':assessment['authorization_sha256'],
        'rows':152,'candidate_occurrences':6706,'arms':list(rank.SCORE_ARMS),'scoring':SCORING,
        'feature_receipt':feature,'compact':compact,'held_owner_key_opened':False}
    return write(args.output/RANK_LOCK,wire(safe))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source-stage','e665-stage','assets','output'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--stage-sha256',required=True)
    modes=p.add_subparsers(dest='mode',required=True)
    fit=modes.add_parser('fit')
    for role in ('fit','tune'):
        fit.add_argument(f'--{role}-worker',required=True,type=Path)
        fit.add_argument(f'--{role}-role-receipt-sha256',required=True)
    score=modes.add_parser('assessment')
    for arg in ('assessment-worker','fit-dir'):
        score.add_argument('--'+arg,required=True,type=Path)
    for arg in ('assessment-role-receipt-sha256','fit-lock-sha256'):
        score.add_argument('--'+arg,required=True)
    args=p.parse_args()
    created=False
    try:
        validate_stage(args.stage_sha256)
        module,e665,lock=import_inputs(args.source_stage,args.e665_stage)
        new_output(args.output)
        created=True
        out=(fit_stage if args.mode=='fit' else assessment_stage)(args,module,e665,lock)
        print(out['sha256'])
    except Exception as exc:
        safe=str(exc)
        if re.fullmatch(r'e668-[a-z0-9-]+',safe) is None:
            safe='e668-typed-owner-local-input-or-runtime-stop'
        if created and not any(args.output.iterdir()):
            write(args.output/'stopped.safe.json',wire(common(args.stage_sha256)|{
                'status':'stopped','role_mode':args.mode,'reason':safe,'held_owner_key_opened':False}))
        raise SystemExit(safe) from None


if __name__=='__main__':
    main()

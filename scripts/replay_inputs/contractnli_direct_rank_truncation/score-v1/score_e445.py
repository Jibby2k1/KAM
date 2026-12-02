"""Blind E445 score production on pinned CPU E419 features and original E433 states."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import os
from pathlib import Path
import stat
import sys

import numpy as np

from geometry_e445 import WIDTHS, parity, scores, tables


ROOT = Path(__file__).resolve().parent
STUDY = 'kam-contractnli-rank-truncation-e445-v1'
PROTOCOL = '4920a227a482968fa4b383b8a9797e6c53c4cb5a73eaab5b333bf77ea1474a1e'
MANIFEST = 'E445_SCORE.sha256'
INHERITED = {
    'grade_e430.py': '09989e440048c7c8eabe574d295fbea38080294d73302ac1dcf1a8dfdb2e8892',
    'metrics_e430.py': 'bfdb49ba182ed0fa4bb6d22d1d87bbf133bb7ed8ddd09343363f5309b71070de',
    'e424_io.py': 'd0980aa7f0aa9f14e6f0cb96f4454979ca39e0967afc56f3112dd078f6569841',
    'supplement_e433.py': 'c2a5b59e747b00fa562e6e5a50e5e6418ef05bea31c0251f53d8a8c6700f9566',
    'metrics_supplement_e433.py': 'f78353a0dad7f1da2831298d351c402ae42d873dd91c9ac4d80df984d5ed5df1',
    'fixture_supplement_e433.py': '5797061eb3eb5a2ee5b99a4de8afaa1be9b221a91f3a8275850cef8a944aca89',
}
LOCAL = {'PROSPECTIVE_E445.md','geometry_e445.py','fixture_e445.py','score_e445.py',
         'fixture_score_e445.py','SCORE_HANDOFF_E445.md','GENERATED_SCORE_E445.safe.json'}
SOURCES = LOCAL | {f'e433-verified/{name}' for name in INHERITED}


def require(value, code):
    if not value:
        raise ValueError(code)


def digest(data):
    return sha256(data).hexdigest()


def verify_source_code(expected):
    raw = (ROOT/MANIFEST).read_bytes()
    require(digest(raw)==expected,'e445-score-stage-manifest')
    items = {}
    for line in raw.decode('ascii').splitlines():
        want,name=line.split(maxsplit=1)
        require(name in SOURCES and name not in items,'e445-score-stage-source-roster')
        path=ROOT/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and digest(path.read_bytes())==want,'e445-score-stage-source-hash')
        items[name]=want
    require(set(items)==SOURCES and items['PROSPECTIVE_E445.md']==PROTOCOL
            and all(items[f'e433-verified/{k}']==v for k,v in INHERITED.items()),'e445-exact-protocol-and-parent-source')


def inherited():
    folder = ROOT/'e433-verified'
    require(not folder.is_symlink() and all(digest((folder/k).read_bytes())==v for k,v in INHERITED.items()),
            'e445-sealed-e433-supplement-source')
    sys.path.insert(0,str(folder))
    try:
        parent=import_module('supplement_e433')
        for name in ('supplement_e433','grade_e430','metrics_e430','metrics_supplement_e433','e424_io'):
            require(Path(sys.modules[name].__file__).resolve()==folder/(name+'.py'),'e445-exact-import-custody')
        return parent, parent.original, parent.parent
    finally:
        sys.path.remove(str(folder))


def features(folder, pin, original, token, token_pin):
    info=folder.stat(follow_symlinks=False)
    require(folder.is_absolute() and folder==folder.resolve() and stat.S_ISDIR(info.st_mode)
            and stat.S_IMODE(info.st_mode)==0o700 and info.st_uid==os.geteuid()
            and {x.name for x in folder.iterdir()}=={'encoding.safe.json','features.private.npz'},
            'e445-owner-encoding-directory')
    e=original.read_doc(folder/'encoding.safe.json',pin)
    require(e['study']=='kam-finqa-frozen-e5-encoded-e419-v2' and e['role']==token['role']
            and e['source_receipt_sha256']==token_pin and e['input_token_sha256']==token['tokens_sha256']
            and e['encoder_revision']==original.E5_REVISION and e['dimension']==384 and e['dtype']=='FP32'
            and e['cuda_device'] is None and e['max_vram_bytes'] is None
            and e['native_ranked_or_any_labels_opened'] is False
            and e['canary']['same_shape_repeat_exact'] is True and e['canary']['duplicate_exact'] is True
            and e['query']['logical_sequences']==token['unique_query_tokens']
            and e['passage']['logical_sequences']==token['unique_passage_tokens'],
            'e445-exact-cpu-e419-encoding-token-bind')
    data=original.read(folder/'features.private.npz',e['features_sha256'],original.MAX_BINARY,private=True)
    with np.load(BytesIO(data),allow_pickle=False) as f:
        require(len(f.files)==2 and set(f.files)=={'query','passage'},'e445-cpu-feature-array-roster')
        result=(f['query'],f['passage'])
    for x,n in zip(result,(token['unique_query_tokens'],token['unique_passage_tokens']),strict=True):
        require(x.dtype==np.float32 and x.shape==(n,384) and np.isfinite(x).all()
                and np.max(abs(np.linalg.norm(x.astype(np.float64),axis=1)-1))<2e-6,
                'e445-normalized-finite-CPU-FP32-features')
    return tuple(x.astype(np.float64) for x in result)


def score_matrix(query,key,qref,kref,offsets,templates,checkpoints,seeds,exact_ranks):
    shape=(len(WIDTHS),len(seeds),len(kref))
    result=np.empty(shape,dtype=np.float64)
    diagnostics=[]
    for j,(seed,beta) in enumerate(zip(seeds,checkpoints,strict=True)):
        require(beta.dtype==np.float32 and beta.shape==(17,384) and np.isfinite(beta).all()
                and np.any(beta),'e445-exact-frozen-beta')
        approximations,note=tables(beta)
        for i,width in enumerate(WIDTHS):
            result[i,j]=scores(query,key,qref,kref,offsets,templates,approximations[width])
            row=note['width_diagnostics'][str(width)]
            change=float(np.max(abs(result[i,j]-result[0,j])))
            limit=row['score_change_bound_for_unit_keys']*(1+2e-6)+1e-10
            require(change<=limit,'e445-observed-logit-bound-under-measured-key-norm')
            row['observed_max_abs_logit_change']=change
            row['observed_changes_within_normalized_bound']=True
        diagnostics.append({'seed':seed,'minimum_singular_value':note['singular_values_descending'][-1],**note})
    rank=np.stack([exact_ranks(s,offsets) for s in result],axis=0)
    require(rank.shape==shape and rank.dtype==np.int32,'e445-full-stable-candidate-rank-array')
    return result,rank,diagnostics


def numeric_parent(args, previous, original, metric):
    spec=original.SOURCE[args.role]
    rank_pin, arrays_pin=previous.PARENT_SCORE[args.role]
    origin=original.read_doc(args.source_aggregate,spec['aggregate'])
    proof=original.read_doc(args.source_verifier,spec['verifier'])
    candidates=original.verify_source(spec,args.role,origin,proof)
    ancestor=original.read_doc(args.e430_selection,previous.PARENT_SELECTION,private=True)
    rank=original.read_doc(args.e430_rank_receipt,rank_pin,private=True)
    original.verify_release(rank,ancestor,previous.PARENT_STAGE,previous.PARENT_SELECTION,spec,origin,candidates)
    require(rank['ranking_sha256']==arrays_pin,'e445-exact-e430-rank-data-pin')
    fit,known=previous.audit_fit(args.e433_selection_dir,args.e433_selection_sha256,ancestor)
    direct=original.read_doc(args.e433_rank_receipt,args.e433_rank_sha256,private=True)
    previous.verify_direct_release(direct,fit,args.e433_selection_sha256,rank,rank_pin)
    x,offsets,_=original.load_ranks(original.read(args.e430_rank_data,arrays_pin,original.MAX_BINARY,private=True),
                                   rank['rows'],candidates)
    original_scores,original_order=previous.read_direct_scores(
        original.read(args.e433_rank_data,direct['ranking_sha256'],original.MAX_BINARY,private=True),
        rank['rows'],candidates,offsets)
    previous.validate_fit_templates(args.fit_token_receipt,args.fit_tokens,ancestor,known)
    token_pin=rank['blind_artifacts']['token_receipt_sha256']
    token=original.read_doc(args.held_token_receipt,token_pin,private=True)
    original.verify_token_receipt(token,spec,origin,rank)
    raw_tokens=original.read(args.held_tokens,token['tokens_sha256'],original.MAX_BINARY,private=True)
    original.verify_references(raw_tokens,token,offsets)
    _,held=previous.template_keys(raw_tokens,token)
    audited=previous.score_audit(original_scores,original_order,offsets,x,held,known,direct)
    require(audited['all_assessed_endpoints_seen_during_fit'] is True and audited['known_endpoints']==rank['rows'],
            'e445-known-template-assessment-only')
    row_by_key={k:i for i,k in enumerate(known)}
    templates=np.array([row_by_key[k] for k in held],dtype=np.int32)
    with np.load(BytesIO(raw_tokens),allow_pickle=False) as z:
        qref,kref=z['query_reference'],z['candidate_reference']
    beta=[]
    for ptr in fit['checkpoints']:
        b=original.read(args.e433_selection_dir/'checkpoints'/ptr['filename'],ptr['sha256'],4*1024**2,private=True)
        with np.load(BytesIO(b),allow_pickle=False) as z:
            beta.append(z['beta'])
    query,key=features(args.encoding,args.encoding_sha256,original,token,token_pin)
    result,ranks,diag=score_matrix(query,key,qref,kref,offsets,templates,beta,metric.SEEDS,metric.exact_ranks)
    portable=parity(result[0],original_scores,offsets,original_order,ranks[0])
    return result,ranks,offsets,{'study':STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':args.stage_sha256,
        'role':spec['prefix'],'parent_e433_selection_sha256':args.e433_selection_sha256,
        'parent_e433_rank_sha256':args.e433_rank_sha256,'parent_e430_rank_sha256':rank_pin,
        'encoding_sha256':args.encoding_sha256,'token_receipt_sha256':token_pin,'candidate_occurrences':candidates,
        'endpoints':rank['rows'],'known_endpoints':audited['known_endpoints'],'widths':list(WIDTHS),
        'seeds':list(metric.SEEDS),'diagnostics_by_seed':diag,'portability':portable,'no_gold_opened':True}


def write_durable(path,data):
    fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    return digest(data)


def seal(path,scores_,ranks,offsets,header,encode):
    require(path.is_absolute() and path.parent==path.parent.resolve() and not path.exists() and not path.is_symlink(),
            'e445-fresh-owner-score-release')
    path.mkdir(mode=0o700)
    packed=BytesIO()
    np.savez(packed,scores=scores_,ranked_ordinals=ranks,candidate_indptr=offsets)
    sha=write_durable(path/'ranking.private.npz',packed.getvalue())
    pin=write_durable(path/'rank.safe.json',encode({**header,'score_data_sha256':sha}))
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return pin


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=('dev','test'),required=True)
    for flag in ('stage-sha256','e433-selection-sha256','e433-rank-sha256','encoding-sha256'):
        p.add_argument('--'+flag,required=True)
    for flag in ('source-aggregate','source-verifier','e430-selection','e430-rank-receipt','e430-rank-data',
                 'e433-selection-dir','e433-rank-receipt','e433-rank-data','fit-token-receipt','fit-tokens',
                 'held-token-receipt','held-tokens','encoding','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    args=p.parse_args()
    try:
        verify_source_code(args.stage_sha256)
        previous,original,metric=inherited()
        result=numeric_parent(args,previous,original,metric)
        print(seal(args.output,*result,previous.encode))
    except (OSError,TypeError,ValueError,KeyError,RuntimeError,OverflowError) as err:
        safe=str(err)
        if type(err) is ValueError and safe.startswith(('e445-','e433-','blind-','joint-','sealed-','held-')):
            raise SystemExit(safe) from None
        raise SystemExit('e445-score-stage-authentication-or-computation') from None


if __name__=='__main__':
    main()

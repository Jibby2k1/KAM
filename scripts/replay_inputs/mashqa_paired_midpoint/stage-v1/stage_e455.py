"""Blind midpoint release and owner join on immutable E451 sealed MASH-QA ranks."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from io import BytesIO
from pathlib import Path
import sys

import numpy as np

from midpoint_e455 import need, projected_fields


HERE=Path(__file__).resolve().parent
STUDY='kam-mashqa-paired-query-midpoint-e455-v1'
PROTOCOL='5a2f87639ab4b402660ff8f1a716e85dff15c6cc0a8b9b6ab768e0632b31f753'
E451_STAGE='25e9f262f45721fd2a7e6180bdd3eddcec686e407645723ef0268fca285eb2b8'
MANIFEST='E455_STAGE.sha256'
LOCAL={'PROSPECTIVE_E455.md','midpoint_e455.py','stage_e455.py','report_e455.py','fixture_e455.py',
       'GENERATED_E455.safe.json','README.md'}


def digest(raw):
    return sha256(raw).hexdigest()


def inherited():
    base=HERE/'e451-verified'
    manifest=base/'E451_STAGE.sha256'
    need(manifest.resolve()==manifest and digest(manifest.read_bytes())==E451_STAGE,'e455-E451-inherited-source-manifest')
    names=[]
    for row in manifest.read_text().splitlines():
        h,name=row.split(maxsplit=1)
        obj=base/name
        need(obj.is_file() and obj.resolve()==obj and digest(obj.read_bytes())==h,'e455-E451-inherited-source-bytes')
        names.append(name)
    sys.path.insert(0,str(base))
    try:
        modules=tuple(import_module(n) for n in ('custody_e451','rank_e451','grade_e451'))
        need(all(Path(m.__file__).resolve()==base/(m.__name__+'.py') for m in modules),
             'e455-E451-inherited-module-provenance')
    finally:
        sys.path.remove(str(base))
    modules[1].verify_source(E451_STAGE)
    return modules,{'e451-verified/'+name for name in (*names,'E451_STAGE.sha256')}


def verify_stage(want,parent_names):
    raw=(HERE/MANIFEST).read_bytes()
    need(digest(raw)==want and digest((HERE/'PROSPECTIVE_E455.md').read_bytes())==PROTOCOL,
         'e455-exact-source-stage-and-prospect')
    expected=LOCAL|parent_names
    seen=set()
    for line in raw.decode('ascii').splitlines():
        pin,name=line.split(maxsplit=1)
        src=HERE/name
        need(name in expected and name not in seen and src.resolve()==src and digest(src.read_bytes())==pin,
             'e455-exact-pinned-file-contents')
        seen.add(name)
    need(seen==expected,'e455-source-stage-file-roster')


def originals(a,modules):
    from types import SimpleNamespace
    c,rank,owner=modules
    s=c.handoff(a.handoff,a.handoff_sha256,a.e450_stage_sha256)
    p=SimpleNamespace(**vars(a))
    p.stage_sha256=E451_STAGE
    fit,_=rank.selected(p,s,a.selection,a.selection_sha256,with_weights=False)
    rating=owner.open_rank(p,s,fit)
    return s,rating


def header(a,rating):
    return {'study':STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,'e451_stage_sha256':E451_STAGE,
            'e450_handoff_sha256':a.handoff_sha256,'e450_stage_sha256':a.e450_stage_sha256,
            'e451_selection_sha256':a.selection_sha256,'e451_rank_sha256':a.rank_sha256,
            'e451_original_score_data_sha256':rating.rank['score_data_sha256'],'role':a.role,
            'rows':rating.rank['rows'],'candidate_occurrences':rating.rank['candidates'],
            'arms':rating.rank['arms'],'native_labels_opened':False,'both_aligned_queries_required':True,
            'score_order_exact_binary64_dyadic':True,'tie_order_original_candidate_ordinal':True}


def write_blind(a,rating,modules):
    c,_,_=modules
    midpoint,groups=projected_fields(rating.scores,rating.offsets)
    wire=c.rank0.numeric_archive({'ranked_ordinals':midpoint,'descending_d_group_by_ordinal':groups,
                                 'candidate_indptr':rating.offsets})
    c.io.fresh_owner(a.output)
    pin=c.io.write_new(a.output/'midpoint.private.npz',wire)
    safe={**header(a,rating),'midpoint_private_sha256':pin}
    return c.io.write_new(a.output/'midpoint.safe.json',c.io.encode(safe))


def read_blind(a,rating,modules):
    c,_,_=modules
    c.ensure_dir(a.midpoint,{'midpoint.safe.json','midpoint.private.npz'})
    released=c.safe(a.midpoint/'midpoint.safe.json',a.midpoint_sha256)
    expected=header(a,rating)
    need(set(released)==set(expected)|{'midpoint_private_sha256'}
         and all(released[k]==value for k,value in expected.items()),'e455-exact-original-and-label-blind-midpoint-release')
    raw=c.io.read_bytes(a.midpoint/'midpoint.private.npz',released['midpoint_private_sha256'],c.CAP)
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        need(len(z.files)==3 and set(z.files)=={'candidate_indptr','ranked_ordinals','descending_d_group_by_ordinal'}
             and z['candidate_indptr'].dtype==np.int64 and np.array_equal(z['candidate_indptr'],rating.offsets),
             'e455-complete-owner-blind-midpoint-array-geometry')
        order,groups=z['ranked_ordinals'],z['descending_d_group_by_ordinal']
    want_order,want_groups=projected_fields(rating.scores,rating.offsets)
    need(order.dtype==groups.dtype==np.int32 and np.array_equal(order,want_order) and np.array_equal(groups,want_groups),
         'e455-verified-midpoint-full-rank-and-tie-group-replay')
    return released,order,groups


def owner_report(a,source,rating,modules):
    c,rank,owner=modules
    release,order,groups=read_blind(a,rating,modules)
    support,widths,unions,pins=owner.open_key(a,source,rating)
    from report_e455 import summarize
    result=summarize(rating,order,groups,support,widths,unions,modules)
    out={'study':STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,'e451_stage_sha256':E451_STAGE,
         'role':a.role,'literal_archive_role':'_test' if a.role=='official-test' else '_val',
         'primary_role':a.role=='official-test','e450_handoff_sha256':a.handoff_sha256,
         'e451_selection_sha256':a.selection_sha256,'e451_rank_sha256':a.rank_sha256,
         'e451_original_score_data_sha256':rating.rank['score_data_sha256'],
         'e455_midpoint_release_sha256':a.midpoint_sha256,'e455_midpoint_numeric_sha256':release['midpoint_private_sha256'],
         'original_e450_support_pins':pins,'owner_gold_opened_after_original_rank_and_midpoint_seals':True,
         'no_model_run_fit_or_held_selection':True,'native_rows_scores_or_labels_exported':False,
         'paired_query_oracle_only':True,'single_query_deployment_claim':False,**result}
    c.io.fresh_owner(a.output)
    return c.io.write_new(a.output/'aggregate.safe.json',c.io.encode(out))


def main():
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='mode',required=True)
    blind,grade=sub.add_parser('blind'),sub.add_parser('grade')
    for p in (blind,grade):
        for f in ('handoff','selection','rank','tokens','output'):
            p.add_argument('--'+f,type=Path,required=True)
        for f in ('handoff-sha256','e450-stage-sha256','stage-sha256','selection-sha256','rank-sha256'):
            p.add_argument('--'+f,required=True)
        p.add_argument('--role',choices=('official-test','official-development'),required=True)
    for f in ('midpoint','labels','twins','strata'):
        grade.add_argument('--'+f,type=Path,required=True)
    grade.add_argument('--midpoint-sha256',required=True)
    a=cli.parse_args()
    try:
        modules,parent_names=inherited()
        verify_stage(a.stage_sha256,parent_names)
        source,rating=originals(a,modules)
        print(write_blind(a,rating,modules) if a.mode=='blind' else owner_report(a,source,rating,modules))
    except (OSError,TypeError,KeyError,ValueError,OverflowError,RuntimeError) as e:
        msg=str(e)
        raise SystemExit(msg if msg.startswith('e455-') else 'e455-original-scope-or-midpoint-custody') from None


if __name__=='__main__':
    main()

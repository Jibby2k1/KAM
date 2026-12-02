"""Owner-only authenticated E491 replay and fixed exact scale-range diagnostics."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np

from scale_e496 import make_profiles, check, CELLS, summaries


HERE=Path(__file__).resolve().parent
STUDY='kam-mashqa-e496-fixed-score-scale-sensitivity-v1'
PROTOCOL='39d4886864659681cdd51080152eb314373bda476a1d5643720381a6aed9f52c'
E491_STAGE='a05bc017f017ed274c69150d8a2295d8a3ae54741ab4c32431a601a8ec870ecc'
E490_PROOF='ec260472197e046456ee438db3606ff2d5bb60106b49fd4c423380ffb8893eb7'
E494_PROOF='7c0b29159f8175c273ab81bbb85ef4921eda05a90ce7c3d289aa7eed05589023'
FILES={'PROSPECTIVE_E496.md','scale_e496.py','owner_e496.py','fixture_e496.py','GENERATED_E496.safe.json','README.md'}


def digest(raw):
    return sha256(raw).hexdigest()


def manifest(p,pin):
    check(p==p.resolve(strict=True) and p.is_file(),'exact-source-manifest-path')
    data=p.read_bytes()
    check(digest(data)==pin,'exact-source-manifest-pin')
    rows={}
    for line in data.decode('ascii').splitlines():
        h,name=line.split('  ',1)
        src=p.parent/name
        check(src==src.resolve(strict=True) and src.is_relative_to(p.parent) and src.is_file()
              and name not in rows and digest(src.read_bytes())==h,'exact-source-manifest-members')
        rows[name]=h
    return rows


def load(a):
    own=manifest(HERE/'E496_STAGE.sha256',a.stage_sha256)
    check(own.keys()==FILES and own['PROSPECTIVE_E496.md']==PROTOCOL,'frozen-scope-and-method')
    check(a.e491_source.is_absolute() and a.e491_source==a.e491_source.resolve(strict=True),'exact-e491-source-root')
    m=manifest(a.e491_source/'E491_STAGE.sha256',E491_STAGE)
    sys.path.insert(0,str(a.e491_source))
    import owner_e491 as e491
    import factorial_e491 as math
    check(e491.MEMBERS==m.keys() and Path(e491.__file__).resolve()==a.e491_source/'owner_e491.py'
          and Path(math.__file__).resolve()==a.e491_source/'factorial_e491.py' and tuple(math.CELLS)==CELLS,
          'unchanged-inherited-factor-and-owner-source')
    e487,informative=e491.verify_source(SimpleNamespace(stage_sha256=E491_STAGE,e487_source=a.e487_source))
    return e491,math,e487,informative


def grade_receipts(a,e491,e487):
    prior=e487.prior
    published=prior.document(a.e491_grade,a.e491_grade_sha256)
    prior.static_fields(published,{'study':e491.STUDY,'stage_sha256':E491_STAGE,'protocol_sha256':e491.PROTOCOL,
                        'e487_grade_sha256':a.e487_grade_sha256,'e487_stage_sha256':e491.E487_STAGE,
                        'e486_rank_sha256':a.rank_sha256,'e486_selection_sha256':a.selection_sha256,
                        'e486_bridge_sha256':a.bridge_sha256,'role':prior.ROLE,
                        'e466_materialization_sha256':prior.E466_SOURCE,'source_candidate_occurrences':prior.SCORE_SHAPE[1],
                        'original_score_rosters_reproduced':len(e487.SEEDS)*3*prior.SCORE_SHAPE[0],
                        'fit_seed_order':list(e487.SEEDS),'diagnostic_uses_both_queries':True,'prior_grade_unchanged':True,
                        'owner_keys_opened_after_full_rank_authentication':True,'row_data_emitted':False},
                       'e496-original-safe-e491-diagnostic')
    old=prior.document(a.e487_grade,a.e487_grade_sha256)
    prior.static_fields(old,{'study':e487.STUDY,'stage_sha256':e491.E487_STAGE,'protocol_sha256':e487.PROTOCOL,
                        'e486_rank_sha256':a.rank_sha256,'e486_selection_sha256':a.selection_sha256,
                        'e486_bridge_sha256':a.bridge_sha256,'role':prior.ROLE,
                        'e466_materialization_sha256':prior.E466_SOURCE,'e466_encoding_sha256':prior.E466_ENCODING,
                        'owner_keys_opened_after_all_rank_authentication':True},'e496-original-safe-e487-owner-grade')
    return published


def execute(a):
    e491,math,e487,informative=load(a)
    prior=e487.prior
    published=grade_receipts(a,e491,e487)
    rank,_,_=e487.trial(a)
    source,qref,kref,offset,values,orders=e487.blind_inputs(a,rank)
    paired=prior.owner_keys(a,source,kref,offset)
    inf=informative(paired,qref,kref)
    scopes={'all_components':np.ones(len(inf),bool),'shared_unequal_informative':inf,'other':~inf,
            'union_at_most_5':paired.union<=5,'union_above_5':paired.union>5,
            'both_endpoints_individually_fit_at_5':paired.both_feasible,'some_endpoint_above_5':~paired.both_feasible}
    seeds=len(e487.SEEDS)
    raw,_=math.panel(values,orders,paired,seeds)
    profiles=make_profiles(values,paired,raw,math,seeds)
    strata=summaries(profiles,raw,published['strata'],scopes,math.METRICS,seeds)
    info={'study':STUDY,'stage_sha256':a.stage_sha256,'protocol_sha256':PROTOCOL,'role':prior.ROLE,
          'e491_source_manifest_sha256':E491_STAGE,'e491_grade_sha256':a.e491_grade_sha256,'e487_grade_sha256':a.e487_grade_sha256,
          'e486_rank_sha256':a.rank_sha256,'e486_selection_sha256':a.selection_sha256,'e486_bridge_sha256':a.bridge_sha256,
          'e490_proof_sha256':E490_PROOF,'e494_proof_sha256':E494_PROOF,'e466_source_sha256':prior.E466_SOURCE,
          'fit_seeds':list(e487.SEEDS),'component_count':len(inf),'source_candidate_occurrences':prior.SCORE_SHAPE[1],
          'original_archived_rank_lists_independently_reproduced':seeds*3*prior.SCORE_SHAPE[0],
          'r1_e491_strict_patterns_and_all_4_metrics_exact_in_all_scopes':True,'strict_pattern_cell_order':list(CELLS),
          'native_exact_rank_and_tie_invariance_for_all_positive_ratios':True,
          'no_rounding_of_rescaled_saved_scores':True,'owner_keys_opened_only_after_full_original_rank_validation':True,
          'hybrid_ranges_for_strict_only':True,'rescaled_native_top5_rank_metrics_unchanged':True,
          'separate_retrospective_deterministic_diagnostic':True,'no_change_to_prior_verdict':True,
          'no_case_data_emitted':True,'strata':strata}
    check(a.output.is_absolute() and a.output.parent==a.output.parent.resolve(strict=True),'fresh-owner-output')
    raw=prior.wire(info)
    fd=os.open(a.output,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as f:
        f.write(raw)
    return digest(raw)


def main():
    p=ArgumentParser(description=__doc__)
    for label in ('e491-source','e491-grade','e487-source','e487-grade','rank','selection','bridge','tokens','materialization','owner','output'):
        p.add_argument('--'+label,required=True,type=Path)
    for label in ('stage-sha256','e491-grade-sha256','e487-grade-sha256','rank-sha256','selection-sha256','bridge-sha256'):
        p.add_argument('--'+label,required=True)
    try:
        print(execute(p.parse_args()))
    except (OSError,ValueError,KeyError,OverflowError,IndexError,TypeError,RuntimeError) as exc:
        why=str(exc)
        raise SystemExit(why if re.fullmatch(r'e(?:471|487|491|496)-[a-zA-Z0-9_-]+',why)
                         else 'e496-owner-validation-stopped') from None


if __name__=='__main__':
    main()

"""Owner-only exact endpoint-scale replay of the original E471 stock and conditional rows."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import os
from pathlib import Path
import re
import sys

import numpy as np

from endpoint_e499 import BANDS, METHODS, SCALES, compare_legacy, from_arrays, need, summarize


HERE=Path(__file__).resolve().parent
STUDY='kam-mashqa-e499-within-checkpoint-endpoint-scale-oracle-v1'
PROTOCOL='2dec96860e2a3454d6af0015681fdd328db62c594a7deeac8bce84143a3cf43b'
E484_STAGE='ae2f1a2952b4914a4e4bab1eb18249c9ca5135ac799ea109ab954a0c984c6ba9'
E471_STAGE='79d2606561b0bcd78ca06c51107859ad9f7191afa4a0a0c879cb5c7610dfc5ee'
E498_PROOF='618299c7d53cbee72881dac48ead9dbb9158d55dd643a86ad1ba1f875b959116'
FILES={'PROSPECTIVE_E499.md','endpoint_e499.py','owner_e499.py','fixture_e499.py','GENERATED_E499.safe.json','README.md'}


def manifest(f,pin):
    need(f==f.resolve(strict=True) and f.is_file(),'exact-source-manifest-path')
    raw=f.read_bytes()
    need(sha256(raw).hexdigest()==pin,'exact-source-manifest-pin')
    paths={}
    for row in raw.decode('ascii').splitlines():
        h,name=row.split('  ',1)
        p=f.parent/name
        need(p.parent==f.parent and name not in paths and p==p.resolve(strict=True) and p.is_file()
             and sha256(p.read_bytes()).hexdigest()==h,'exact-source-manifest-member')
        paths[name]=h
    return paths


def source(a):
    pins=manifest(HERE/'E499_STAGE.sha256',a.stage_sha256)
    need(pins.keys()==FILES and pins['PROSPECTIVE_E499.md']==PROTOCOL,'prospective-source-lock')
    need(a.e484_source.is_absolute() and a.e484_source==a.e484_source.resolve(strict=True),'exact-e484-source-root')
    manifest(a.e484_source/'E484_STAGE.sha256',E484_STAGE)
    sys.path.insert(0,str(a.e484_source))
    import owner_e484 as inherited
    need(Path(inherited.__file__).resolve()==a.e484_source/'owner_e484.py' and inherited.PARENT_STAGE==E471_STAGE,
         'exact-inherited-owner-entrypoint')
    prior=inherited.verified_parent(a.e471_source)
    inherited.stage(E484_STAGE,prior)
    return inherited,prior


def receipt_auth(a,ancestor,prior):
    e471=prior.document(a.e471_grade,a.e471_grade_sha256,private=True)
    prior.static_fields(e471,{'study':prior.STUDY,'stage_sha256':E471_STAGE,'role':prior.ROLE,
                            'stock_receipt_sha256':a.stock_sha256,'corrected_receipt_sha256':a.corrected_sha256,
                            'fit_receipt_sha256':a.fit_sha256,'calibration_receipt_sha256':a.calibration_sha256,
                            'all_rank_files_authenticated_before_owner_keys':True},'e499-exact-e471-grade-parent')
    e484=prior.document(a.e484_grade,a.e484_grade_sha256,private=True)
    prior.static_fields(e484,{'study':'kam-mashqa-e484-exact-center-transitions-v1','protocol_sha256':ancestor.PROTOCOL,
                            'stage_sha256':E484_STAGE,'role':prior.ROLE,'e471_grade_sha256':a.e471_grade_sha256,
                            'stock_receipt_sha256':a.stock_sha256,'corrected_receipt_sha256':a.corrected_sha256,
                            'evaluation_only_center_oracle':True,'new_model_or_held_selection':False},
                           'e499-exact-e484-transitions-parent')
    return e471,e484


def bind_blind(a,prior):
    stock,corrected=prior.rank_documents(a)
    material,refs,offsets=prior.token_order(a,stock)
    s,sr=prior.numerical_rank(a.stock,stock,offsets,18)
    c,cr=prior.numerical_rank(a.corrected,corrected,offsets,20)
    need(np.array_equal(s[3:8].view(np.uint64),c[:5].view(np.uint64)) and np.array_equal(sr[3:8],cr[:5]),
         'e484-exact-stock-zero-correction-score-bit-and-rank-parity')
    need(prior.stock_arms()[3:8]==[{'arm':'true','seed':k} for k in prior.SEEDS]
         and prior.adjusted_arms()[10:15]==[{'arm':'conditional','seed':k} for k in prior.SEEDS],
         'exact-five-ordinary-and-conditional-lanes')
    return material,refs,offsets,s[3:8],sr[3:8],c[10:15],cr[10:15]


def execute(a):
    inherited,prior=source(a)
    e471,e484=receipt_auth(a,inherited,prior)
    material,ref,offset,*num=bind_blind(a,prior)
    # Owner annotations stay unopened until both original rank carriers have been authenticated in full.
    paired=prior.owner_keys(a,material,ref,offset)
    runs=len(prior.SEEDS)
    profiles=from_arrays(*num,paired,runs)
    compare_legacy(profiles,e471,e484,runs)
    needs={'all_components':np.ones(len(paired.pairs),bool),'union_fits_at_five':paired.union<=5,
           'union_above_five':paired.union>5,'both_endpoint_supports_fit_at_five':paired.both_feasible,
           'some_endpoint_support_above_five':~paired.both_feasible}
    need(set(needs)==set(e471['strata']),'original-frozen-source-scope-list')
    rows={name:summarize(profiles,mask,runs) for name,mask in needs.items()}
    for scope,result in rows.items():
        inherited_scope=e471['strata'][scope]
        need(result['components']==inherited_scope['components'],'original-source-scope-counts')
        for method in METHODS:
            flag=result['pooled'][method]['native_strict_reversal']['fraction']
            need(float(F(flag))==inherited_scope['means'][method]['strict_exclusive'],'exact-subgroup-native-strict-parity')
    info={'study':STUDY,'stage_sha256':a.stage_sha256,'protocol_sha256':PROTOCOL,'role':prior.ROLE,
          'e471_stage_sha256':E471_STAGE,'e484_stage_sha256':E484_STAGE,'e498_proof_sha256':E498_PROOF,
          'e471_grade_sha256':a.e471_grade_sha256,'e484_grade_sha256':a.e484_grade_sha256,
          'stock_rank_sha256':a.stock_sha256,'corrected_rank_sha256':a.corrected_sha256,
          'e466_source_sha256':prior.E466_SOURCE,'stock_and_conditional_seed_order':list(prior.SEEDS),
          'components':len(paired.pairs),'exact_rank_and_tie_replay_query_lists':2*runs*prior.SCORE_SHAPE[0],
          'positive_exact_scales_explicitly_replayed_for_native_order':[str(s) for s in SCALES],
          'all_positive_exact_native_rank_and_tie_invariance':True,
          'ratio_one_exact_e484_and_e471_direction_reproduction':True,
          'stock_and_conditional_ratio_one_direction_vectors_exactly_equal':True,
          'both_full_blind_rank_files_authenticated_before_owner_keys':True,
          'same_original_nonadjacent_role_orientation':True,'reciprocal_closed_ratio_bands':{k:list(map(str,v)) for k,v in BANDS.items()},
          'existential_ratio_may_differ_per_trial':True,'fixed_cohort_envelope_uses_one_ratio_across_all_trials':True,
          'only_retrospective_descriptive_oracle':True,'no_new_operating_point_or_prior_verdict_change':True,
          'row_data_emitted':False,'strata':rows}
    need(a.output.is_absolute() and a.output.parent==a.output.parent.resolve(strict=True),'fresh-owner-output')
    raw=prior.wire(info)
    fd=os.open(a.output,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as out:
        out.write(raw)
    return sha256(raw).hexdigest()


def main():
    parser=ArgumentParser(description=__doc__)
    for k in ('e484-source','e484-grade','e471-source','e471-grade','stock','corrected','tokens','materialization',
              'stock-selection','fit','calibration','owner','output'):
        parser.add_argument('--'+k,required=True,type=Path)
    for k in ('stage-sha256','e484-grade-sha256','e471-grade-sha256','stock-sha256','corrected-sha256','e470-stage-sha256',
              'e470-protocol-sha256','e472-stage-sha256','e472-protocol-sha256','fit-sha256','calibration-sha256'):
        parser.add_argument('--'+k,required=True)
    try:
        print(execute(parser.parse_args()))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,OverflowError,IndexError) as exc:
        msg=str(exc)
        raise SystemExit(msg if re.fullmatch(r'e(?:471|484|499)-[a-zA-Z0-9_-]+',msg) else 'e499-owner-validation-stopped') from None


if __name__=='__main__':
    main()

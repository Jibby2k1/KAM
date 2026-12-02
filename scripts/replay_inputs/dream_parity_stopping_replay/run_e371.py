"""Owner-only phased replay for DREAM's fixed partial answer-layout policy."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path

from policy_e371 import (
    VIEW_ORDER, act, conformal, first_max, fit_slope, normalized_remaining_errors, upper_exact,
)


STUDY="kam-e371-dream-fixed-parity-stopping-v1"
SOURCE="76ad8d5344fa8ea994af67678f6625700f0254790e5d2ea928026bc1173f048f"
FINAL="00424c19a99ead064e27d3bc1c54d6274c4f7a6f2ced5c4502bc942e173c4233"
OLD_ROLE_COUNTS={"slope_fit":192,"calibration":384,"assessment":701}
MODELS=("0-untouched-pretrained",*(f"{seed}-lower_lr_kl05-{arm}"
        for seed in (731201,731211,731221) for arm in ("kam","dot")))
OWNER_LAYOUTS=("letter-012","letter-021","letter-102","letter-120","letter-201","letter-210")
ORDINALS=tuple(OWNER_LAYOUTS.index(mode) for mode in VIEW_ORDER)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def get(path,pin,cap=32*1024*1024):
    check(path.is_file() and not path.is_symlink() and path.stat().st_mode&0o077==0,"invalid_owner_input")
    with path.open("rb") as stream:
        raw=stream.read(cap+1)
    check(0<len(raw)<=cap and sha256(raw).hexdigest()==pin,"owner_input_commitment_mismatch")
    def pairs(values):
        result=dict(values)
        check(len(result)==len(values),"duplicate_owner_key")
        return result
    return json.loads(raw,object_pairs_hook=pairs)


def put(path,record):
    data=(json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    check(path.parent.is_dir() and not path.parent.is_symlink(),"invalid_owner_output_parent")
    with path.open("xb") as handle:
        os.fchmod(handle.fileno(),0o600)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return sha256(data).hexdigest()


@lru_cache(maxsize=1)
def proof_manifest():
    here=Path(__file__).resolve().parent
    raw=(here/"E371_STAGE.sha256").read_bytes()
    members={}
    for line in raw.decode("ascii").splitlines():
        pin,name=line.split(maxsplit=1)
        item=here/name
        check(name not in members and item.resolve().parent==here and not item.is_symlink()
              and sha256(item.read_bytes()).hexdigest()==pin,"E371_stage_member_changed")
        members[name]=pin
    check(set(members)=={"PROSPECTIVE_E371.md","policy_e371.py","run_e371.py","fixture_e371.py"},
          "E371_stage_roster_changed")
    return sha256(raw).hexdigest()


def source_receipt(args):
    report=get(args.source_roles/"roles.safe.json",args.source_roles_sha256,131072)
    check(report["status"]=="separate-owner-role-references-sealed-no-policy-assessment" and
          report["source_receipt_sha256"]==SOURCE and report["E359_final_protocol_sha256"]==FINAL and
          report["native_questions"]==2040 and report["reader_count"]==7 and report["no_author_key_access"] is True and
          report["assessment_actions_yet_evaluated"] is False and
          {name:row["components"] for name,row in report["reference_roles"].items()}==OLD_ROLE_COUNTS and
          sum(row["questions"] for row in report["reference_roles"].values())==2040,
          "frozen_E361_reference_scope_changed")
    return report


def decode_role(args,source,role):
    stamp=source["reference_roles"][role]
    ref=get(args.source_roles/role/"complete-six-view.owner.json",stamp["private_reference_sha256"])
    check(ref["role"]==role and tuple(ref["layout_order"])==OWNER_LAYOUTS and
          ref["letters_qualification_sha256"]==source["letters_qualification_sha256"] and
          ref["E359_final_protocol_sha256"]==FINAL and ref["gold_accessed"] is False,
          "source_role_wrong_phase_or_parent")
    components=ref["component_ordinals"]
    flat=[]
    for g in components:
        check(type(g) is list and g and len(g)==len(set(g)) and
              all(type(i) is int and 0<=i<2040 for i in g),"invalid_component_members")
        flat.extend(g)
    check(len(flat)==len(set(flat))==len(ref["rows"])==stamp["questions"] and len(components)==stamp["components"]
          and [x["ordinal"] for x in ref["rows"]]==sorted(flat),"reference_denominator_or_order_changed")
    lookup={}
    for row in ref["rows"]:
        check(tuple(model["model_key"] for model in row["models"])==MODELS,"reader_order_changed")
        lookup[row["ordinal"]]=row["models"]
    return components,lookup


def read_triplet(row,stage):
    scores=row["aligned_by_layout"][ORDINALS[stage]]
    check(type(scores) is list and len(scores)==3 and all(type(x) in (float,int) and isfinite(x)
          for x in scores),"nonfinite_or_incomplete_layout_row")
    return tuple(map(F,scores))


def all_views(model):
    check(len(model["aligned_by_layout"])==6,"incomplete_layout_roster")
    return tuple(read_triplet(model,i) for i in range(6))


def unpack(ratio):
    check(type(ratio) is str and len(ratio)<16384,"invalid_rational_field")
    value=F(ratio)
    check(str(value)==ratio,"noncanonical_rational_field")
    return value


def common(args):
    return {"study":STUDY,"generated_method_manifest_sha256":proof_manifest(),
            "source_roles_sha256":args.source_roles_sha256,"author_key_accessed":False}


def read_fit(args):
    receipt=get(args.fit,args.fit_sha256)
    check(all(receipt[k]==v for k,v in common(args).items()) and receipt["phase"]=="slope_fit" and
          receipt["groups"]==192 and len(receipt["slopes"])==7,"wrong_frozen_slope_fit")
    slopes=tuple(map(unpack,receipt["slopes"]))
    check(all(F(1,4)<=x<=4 for x in slopes),"invalid_frozen_slope")
    return slopes


def read_cal(args):
    receipt=get(args.cal,args.cal_sha256)
    check(all(receipt[k]==v for k,v in common(args).items()) and receipt["phase"]=="calibration" and
          receipt["groups"]==384 and receipt["rank"]==382 and receipt["fit_sha256"]==args.fit_sha256,
          "wrong_frozen_group_calibration")
    value=unpack(receipt["radius"])
    check(value>=0,"negative_frozen_radius")
    return value


def fit(args,source):
    groups,lookup=decode_role(args,source,"slope_fit")
    slopes=[fit_slope(all_views(row[slot]) for row in lookup.values()) for slot in range(7)]
    return {**common(args),"phase":"slope_fit","groups":len(groups),"questions":len(lookup),"slopes":list(map(str,slopes))}


def calibrate(args,source):
    slopes=read_fit(args)
    groups,lookup=decode_role(args,source,"calibration")
    scores=[max(max(normalized_remaining_errors(all_views(item),beta))
                for i in group for beta,item in zip(slopes,lookup[i],strict=True)) for group in groups]
    rank,radius=conformal(scores)
    check(rank==382 and radius is not None,"fixed_conformal_rank_changed")
    return {**common(args),"phase":"calibration","groups":len(groups),"questions":len(lookup),
            "fit_sha256":args.fit_sha256,"rank":rank,"radius":str(radius)}


def decisions_for(lookup,slopes,radius):
    return [{"ordinal":i,"decisions":[list(act(lambda k:read_triplet(row,k),beta,radius))
             for beta,row in zip(slopes,items,strict=True)]} for i,items in lookup.items()]


def actions(args,source):
    slope,radius=read_fit(args),read_cal(args)
    groups,lookup=decode_role(args,source,"assessment")
    return {**common(args),"phase":"assessment_actions","groups":len(groups),"questions":len(lookup),
            "fit_sha256":args.fit_sha256,"calibration_sha256":args.cal_sha256,
            "actions":decisions_for(lookup,slope,radius)}


def grade(args,source):
    slope,radius=read_fit(args),read_cal(args)
    seal=get(args.actions,args.actions_sha256)
    check(all(seal[k]==v for k,v in common(args).items()) and seal["phase"]=="assessment_actions"
          and seal["fit_sha256"]==args.fit_sha256 and seal["calibration_sha256"]==args.cal_sha256,
          "invalid_assessment_action_seal")
    groups,lookup=decode_role(args,source,"assessment")
    check((seal["groups"],seal["questions"])==(len(groups),len(lookup)) and
          seal["actions"]==decisions_for(lookup,slope,radius),"recorded_prefix_decisions_differ")
    recorded={x["ordinal"]:x["decisions"] for x in seal["actions"]}
    stage_histogram=Counter()
    by_reader=[Counter() for _ in MODELS]
    any_mismatch=exceedance_groups=parity_mismatches=0
    for group in groups:
        mismatch=False
        exceedance=False
        for i in group:
            for slot,(model,beta,(guess,stage)) in enumerate(zip(lookup[i],slope,recorded[i],strict=True)):
                views=all_views(model)
                exact=first_max(tuple(map(sum,zip(*views,strict=True))))
                actual=model["exact_six_winner"]
                check(type(actual) is int and actual==first_max(model["exact_six_score_average"]),
                      "original_reference_early_tie_inconsistent")
                parity_mismatches+=int(actual!=exact)
                mismatch|=guess!=actual
                stage_histogram[str(stage)]+=1
                counts=by_reader[slot]
                counts[f"read_{stage}"]+=1
                counts["mismatches"]+=int(guess!=actual)
                for current,error in enumerate(normalized_remaining_errors(views,beta),3):
                    counts[f"budget_exceedance_stage_{current}"]+=int(error>radius)
                    exceedance|=error>radius
        any_mismatch+=int(mismatch)
        exceedance_groups+=int(exceedance)
    total=len(lookup)*len(MODELS)
    check(sum(stage_histogram.values())==total,"assessment_effect_denominator_mismatch")
    upper=upper_exact(any_mismatch,len(groups))
    early=total-stage_histogram["6"]
    return {**common(args),"phase":"safe_assessment","assessment_groups":len(groups),"assessment_questions":len(lookup),
            "question_reader_pairs":total,"group_any_mismatches":any_mismatch,"group_upper_one_sided_95":upper,
            "row_reader_mismatch_count":sum(x["mismatches"] for x in by_reader),
            "group_any_budget_exceedances":exceedance_groups,"stored_vs_exact_reference_winner_mismatches":parity_mismatches,
            "layout_count_histogram":dict(stage_histogram),"early_rows":early,"early_fraction":early/total,
            "mean_layouts_read":sum(int(k)*v for k,v in stage_histogram.items())/total,
            "by_reader":dict(zip(MODELS,map(dict,by_reader),strict=True)),
            "passes_empirical_group_assessment":upper<.01 and 10*early>=3*total and parity_mismatches==0,
            "numeric_fallback_parity_and_serving_ms_measured":False,
            "fit_sha256":args.fit_sha256,"cal_sha256":args.cal_sha256,"actions_sha256":args.actions_sha256}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source-roles",type=Path,required=True)
    cli.add_argument("--source-roles-sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    choices=cli.add_subparsers(dest="phase",required=True)
    phases={"fit":fit,"calibrate":calibrate,"actions":actions,"grade":grade}
    for k in phases:
        part=choices.add_parser(k)
        for first,field in zip(("calibrate","actions","grade"),("fit","cal","actions"),strict=True):
            if tuple(phases).index(k)>=tuple(phases).index(first):
                part.add_argument("--"+field,type=Path,required=True)
                part.add_argument("--"+field+"-sha256",required=True)
    args=cli.parse_args()
    os.umask(0o077)
    source=source_receipt(args)
    print(put(args.output,phases[args.phase](args,source)))


if __name__=="__main__":
    main()

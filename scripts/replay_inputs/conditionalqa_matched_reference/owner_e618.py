"""Retrospective owner-only equal observable displacement comparison."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from fractions import Fraction as Q
import json
import re
import resource
import sys
from time import perf_counter

from equalize_e618 import ARMS, aggregate, differences, metrics, need, plan

HERE = Path(__file__).resolve().parent
STUDY = "kam-e618-conditionalqa-matched-reference-energy-v1"
PROTOCOL = "3d7b685e7a9502a7335052625aa01d15a7d5e869f5813595564fd8d37e4c348b"
FIT_SUMMARY = "a652dee9916dd3b21edbfb141707a56bcecc85b7511c82d49b1915e9b6755997"
FIT_STAGE = "086cb13b826020f6872da5245deb9ede1f254205b55071b30cd5bc180a601eee"
E588_FILES = {"PROSPECTIVE_E588.md","README.md","dose.py","owner_e588.py","fixture_e588.py","generated.safe.json","check.sh"}
FILES = {"PROSPECTIVE_E618.md","README.md","equalize_e618.py","owner_e618.py","fixture_e618.py","generated.safe.json",
         "operating-points.safe.json"}
MAX_WALL = 180


def checked_manifest(path, name, pin, files):
    need(path.is_absolute() and path.resolve(strict=True)==path, "canonical-source-root")
    location=path/name
    need(0<location.stat().st_size<=8192 and location.resolve(strict=True)==location,"bounded-source-manifest")
    raw=location.read_bytes()
    need(sha256(raw).hexdigest()==pin,"exact-source-manifest")
    members={}
    for row in raw.decode("ascii").splitlines():
        digest,member=row.split("  ",1)
        p=path/member
        need(member in files and member not in members and p.is_file() and p.resolve(strict=True)==p
             and 0<p.stat().st_size<=64*1024 and sha256(p.read_bytes()).hexdigest()==digest,
             "exact-staged-member")
        members[member]=digest
    need(set(members)==files,"exact-source-members")
    return members


def read_fit(e615_fit):
    need(e615_fit.is_absolute() and e615_fit.resolve(strict=True)==e615_fit and
         0<e615_fit.stat().st_size<=32768,"bounded-fit-aggregate")
    data=e615_fit.read_bytes()
    need(sha256(data).hexdigest()==FIT_SUMMARY,"exact-fit-only-energy")
    val=json.loads(data)
    need(val["stage_sha256"]==FIT_STAGE and val["status"]=="fit-reference-aggregate-complete"
         and val["fit_components"]==235 and val["original_query_occurrences"]==470
         and val["native_tune_or_held_data_opened"] is False and val["gold_or_support_data_opened"] is False
         and val["same_exact_query_and_contrast_marginals_by_construction"] is True,
         "authenticated-fit-only-operating-points")
    return val


def as_count(report, key, count, divisor):
    need(report[key]==count/divisor, "original-archive-metric-parity")


def baseline_parity(table, reference):
    for name,row in table.items():
        historical=reference[name]
        for field in ("direction","raw_strict","direction_bottleneck_tie","raw_bottleneck_tie"):
            as_count(historical,field,row[field],401)
        as_count(historical,"both_complete_at_5",row["both_complete_at_five"],401)
        as_count(historical,"raw_strict_and_both_complete_at_5",row["raw_strict_and_both_complete_at_five"],401)
        as_count(historical,"endpoint_complete_at_5",row["endpoint_complete_at_five"],802)
        for key,pre in (("average_precision","endpoint_ap"),("recall_at_five","endpoint_recall_at_5")):
            need(abs(row[key]-historical[pre])<=2e-15,"independent-average-metric-parity")


def run(args):
    started=perf_counter()
    own=checked_manifest(HERE,"E618_STAGE.sha256",args.stage_sha256,FILES)
    need(own["PROSPECTIVE_E618.md"]==PROTOCOL,"fixed-e618-prospective")
    fit=read_fit(args.e615_fit)
    points=plan(fit)
    need(json.loads((HERE/"operating-points.safe.json").read_bytes())==points,"sealed-fit-points-before-conditionalqa")
    checked_manifest(args.e588_source,"E588_STAGE.sha256",args.e588_stage_sha256,E588_FILES)
    sys.path.insert(0,str(args.e588_source))
    try:
        prior=import_module("owner_e588")
        dose=import_module("dose")
        need(Path(prior.__file__).resolve()==args.e588_source/"owner_e588.py" and
             Path(dose.__file__).resolve()==args.e588_source/"dose.py", "exact-inherited-dose-sources")
    finally:
        sys.path.pop(0)
    c,g,scope=prior.bind_parent(args.e581_stage)
    config=c.record(args.e581_config,None,private=True)
    old=c.record(args.e581_grade,prior.E581_GRADE,private=True)
    registered=prior.admit_completed(c,g,scope,config,old)
    src,rank,arr=g.rank_auth(config,scope,c.HELD)
    need(rank["ranking_sha256"]==old["ranking_sha256"]
         and src["source_safe_sha256"]==old["source_safe_sha256"], "same-complete-benchmark-score-fields")
    vals,ptr=arr["scores"],arr["candidate_indptr"]
    need(len(ptr)==803 and ptr[-1]==81_558,"original-candidate-denominators")
    # Owner supports open only after original frozen ranks and E615 points authenticate.
    key=c.record(config["gold"],src["owner_gold_key_sha256"],private=True,cap=3*c.MIB)
    joined=g.owner_pairs(key,src,arr)
    need(len(joined)==401 and sum(max(map(len,x[1]))<=5 for x in joined)==241,"fixed-source-arity")
    positions={name:i for i,name in enumerate(c.ARMS[c.HELD])}
    by_arm={}
    for arm in (*ARMS,"zero"):
        zero,active=vals[positions["zero"]],vals[positions[arm]]
        rows=[(dose.dyadic_columns((prior.score_view(zero,ptr,i),prior.score_view(zero,ptr,j),
                                   prior.score_view(active,ptr,i),prior.score_view(active,ptr,j))),support,exclusive)
              for (i,j),support,exclusive,_ in joined]
        schedules={name: Q(info[arm]["multiplier_exact"]) for name,info in points.items()} if arm!="zero" else {}
        schedules["original"]=Q(1)
        by_arm[arm]={name:[metrics(lifted,q,support,ex) for lifted,support,ex in rows] for name,q in schedules.items()}
    stock={k:aggregate(v["original"]) for k,v in by_arm.items()}
    baseline_parity(stock,registered["arms"])
    at_points={}
    for stamp in points:
        arms={arm:aggregate(by_arm[arm][stamp]) for arm in ARMS}
        delta={arm:differences(by_arm["directional"][stamp],by_arm[arm][stamp])
               for arm in ("ordinary","swapped","directional_svd16")}
        at_points[stamp]={"arms":arms,"directional_paired_deltas":delta,
                          "direction_reaches_five_point_arithmetic_vs_both":all(
                              20*delta[arm]["direction"]["net_success_count"]>=401 for arm in ("ordinary","swapped"))}
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    elapsed=perf_counter()-started
    need(elapsed<MAX_WALL and rss<=2*1024**3,"registered-resource-limits")
    return c.release(args.output,"matched-energy.safe.json",{
        "study":STUDY,"role":c.HELD,"stage_sha256":args.stage_sha256,"protocol_sha256":PROTOCOL,
        "fit_energy_sha256":FIT_SUMMARY,"e581_stage_sha256":prior.E581_STAGE,
        "e581_grade_sha256":prior.E581_GRADE,"e581_rank_sha256":prior.E581_RANK,
        "e588_stage_sha256":args.e588_stage_sha256,"complete_source_verified":True,
        "fixed_operating_points_verified_before_held_read":True,
        "archived_ordinary_metrics_reproduced":True,"stock":stock,"fit_reference_contracts":points,
        "fixed_point_panel":at_points,"energy_rms_relative_tolerance_exact":"1/32768",
        "retrospective_reused_panel_only":True,"no_adjusted_checkpoints_or_predictive_assessment":True,
        "no_row_scores_ordinals_supports_or_private_files_emitted":True,
        "pairs":401,"endpoints":802,"candidate_occurrences":81_558,"both_size_eligible":241,
        "wall_seconds":elapsed,"peak_resident_bytes":rss})


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ("e615-fit","e588-source","e581-stage","e581-config","e581-grade","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("stage-sha256","e588-stage-sha256"):
        parser.add_argument("--"+name,required=True)
    try:
        print(run(parser.parse_args()))
    except (TypeError,ValueError,KeyError,OSError,RuntimeError,OverflowError) as exc:
        msg=str(exc)
        raise SystemExit(msg if re.fullmatch(r"e618-[a-z0-9-]+",msg) else "e618-source-or-numerical-stop") from None


if __name__=="__main__":
    main()

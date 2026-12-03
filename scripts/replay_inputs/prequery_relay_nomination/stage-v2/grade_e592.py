"""Owner-local exact E586 nomination grade using complete compact statistics."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
from importlib import import_module, util
from io import BytesIO
from itertools import product
from math import fsum, isfinite
import os
from pathlib import Path
import re
import stat
import sys
from types import SimpleNamespace
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
E586 = "5efca4880b24bcb86fa6adcb0aad0e2196da695d5aea5da804b3e5876bb34084"
E587 = "679358e5b9fef83dd9be34a5a3e31002d791a31d864db09b35c2df775a78e952"
RUN = "41bbd49f7ec5969b29f72909cb1b825a8f37345a246a2729a9d2faf01c5b41a6"
MATERIALIZER = "11395842c064fec71031395c0149e4835da174a973e07810c73f3923bfa53e00"
STUDY = "kam-e592-e585-owner-nomination-grade-v1"
FILES = {"PROSPECTIVE_E592.md", "README.md", "grade_e592.py", "fixture_e592.py", "generated.safe.json"}
RUNTIME = {"gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "torch": "2.8.0+cu128",
           "transformers": "5.14.0", "tokenizers": "0.22.2"}
KEY_FIELDS = {"family","panel","world","candidate_ids_ascending","true_token_id","other_token_id","cell","shuffled_true_token_id"}
COUNT = 64
SITES = tuple(product((8,16,24),(23,26,32,38)))
PANELS = ("factual", "wrong-drawer")
SHAMS = ("global-signed","block")
ARMS = ("active", *SHAMS)
HEX = re.compile(r"[0-9a-f]{64}\Z")


def need(ok, reason):
    if not ok:
        raise ValueError("e592-" + reason)


def sha(raw):
    return sha256(raw).hexdigest()


def pin(s):
    return type(s) is str and HEX.fullmatch(s) is not None


def fields(obj, fixed, extras, reason):
    need(type(obj) is dict and set(obj)==set(fixed)|set(extras) and
         all(type(obj[k]) is type(v) and obj[k]==v for k,v in fixed.items()),reason)


def owner_directory(p, names):
    need(p.is_absolute() and p.is_dir() and p.resolve(strict=True)==p and
         {item.name for item in p.iterdir()}==set(names), "exact_canonical_role_file_roster")


def private_code(path, want, limit):
    need(path.is_absolute() and path.resolve(strict=True)==path and path.is_file() and 0<path.stat().st_size<=limit,
         "canonical_bound_public_source")
    raw = path.read_bytes()
    need(sha(raw)==want,"exact_public_source_bytes")
    return raw


def stages(runner, materializer, want=None):
    raw=private_code(runner/"E586_STAGE.sha256",E586,16384)
    seen=set()
    for entry in raw.decode("ascii").splitlines():
        digest,file=entry.split("  ",1)
        need(Path(file).name==file and file not in seen,"exact_preimport_e586_member")
        private_code(runner/file,digest,131072)
        seen.add(file)
    need({"run_e586.py","relay_e586.py","prelayer_e586.py"}<=seen,"required_runtime_dependencies_verified_before_import")
    private_code(runner/"run_e586.py",RUN,131072)
    sys.path.insert(0,str(runner))
    try:
        e=import_module("run_e586")
        core=import_module("relay_e586")
        hooks=import_module("prelayer_e586")
        need(all(Path(x.__file__).resolve()==runner/(x.__name__+".py") for x in (e,core,hooks)),
             "canonical_exact_inherited_runtime_sources")
    finally:
        sys.path.remove(str(runner))
    lock=e.local(SimpleNamespace(stage_sha256=E586))
    need((core.SITES,core.FAMILIES,core.ARMS,core.PANELS)==(SITES,COUNT,ARMS,PANELS),"fixed_runner_abi")
    private_code(materializer/"E587_STAGE.sha256",E587,16384)
    source=materializer/"materialize_e587.py"
    private_code(source,MATERIALIZER,131072)
    module=util.spec_from_file_location("e592_e587",source)
    owner=util.module_from_spec(module)
    sys.modules[module.name]=owner
    module.loader.exec_module(owner)
    history,reference,registration=owner.stage(E587)
    need((lock["e587_stage_sha256"],lock["e587_source_lock_sha256"],lock["e587_protocol_sha256"],
          lock["e587_nomination_identity_sha256"])==(E587,reference,history["protocol_sha256"],
                                                     history["identity_roster_sha256_nomination"]),
          "same_runner_and_materializer_contract")
    source_scope={}
    if want is not None:
        manifest=e.auth_manifest(HERE,"E592_STAGE.sha256",want)
        need(set(manifest)==FILES,"exact_own_manifest_roster")
        source_scope={"stage_sha256":want,"protocol_sha256":manifest["PROSPECTIVE_E592.md"]}
    return e,core,owner,lock,history,registration,source_scope


@cache
def expected_transform(site):
    trace=sha256()
    width=4096
    for ordinal in range(COUNT):
        for sham in SHAMS:
            base=f"kam-e585-sham-v1|{ordinal}|{site[0]}|{site[1]}|{sham}".encode()
            rng=np.random.Generator(np.random.PCG64(int.from_bytes(sha256(base).digest()[:16],"big")))
            if sham=="global-signed":
                perm=rng.permutation(width)
                signs=2*rng.integers(0,2,width,dtype=np.int64)-1
            else:
                perm=np.concatenate([rng.permutation(64)+j for j in range(0,width,64)])
                signs=np.ones(width,np.int8)
            trace.update(perm.astype("<i8").tobytes())
            trace.update(signs.astype("i1").tobytes())
    return trace.hexdigest()


def technical(e,core,lock,common,receipt):
    fixed={"status":"technical-pass","full_vocab_arrays_archived":False,"tf32":False,"prelayer_edit_width":4096,
           "first_eight_nomination_indices":list(range(8)),"nohook_first_eight_full_vocab_rows":32,
           "snapshot_flag_full_vocab_rows":32,"pristine_reload_full_vocab_rows":32,
           "stock_recorder_confined_to_technical_object":True}
    fields(receipt,common|fixed,{"cuda_reserved_cap_bytes","technical_peak_reserved_bytes","site_checks"},
           "exact_complete_technical_receipt")
    cap=receipt["cuda_reserved_cap_bytes"]
    peak=receipt["technical_peak_reserved_bytes"]
    need(type(cap) is type(peak) is int and 0<peak<=cap<=lock["max_cuda_reserved_bytes"],
         "technical_reserved_requirement")
    table=receipt["site_checks"]
    need(type(table) is dict and set(table)=={core.site_tag(site) for site in SITES},"every_registered_site_has_technical_status")
    usable={}
    for site in SITES:
        tag=core.site_tag(site)
        row=table[tag]
        known={"site":list(site),"capture_only_exact_full_vocab_rows":32,"own_world_noop_exact_full_vocab_rows":32,
               "unchanged_off_site_input_checks_on_every_edited_call":True,
               "complete_host_views":256,"captured_donor_query_bit_pairs":128,
               "sham_transform_sha256":expected_transform(site)}
        extras={"zero_active_delta_views","matched_sham_views","nonfinite_sham_views","geometry_eligible",
                "earlier_prefix_snapshot_row_matches"}
        fields(row,known,extras,"exact_per_coordinate_technical_and_transform_results")
        good,bad=row["matched_sham_views"],row["nonfinite_sham_views"]
        zero=row["zero_active_delta_views"]
        need(type(zero) is int and 0<=zero<=256 and zero%4==0 and type(good) is type(bad) is dict and
             set(good)==set(bad)==set(SHAMS) and all(type(d[s]) is int and 0<=d[s]<=256 and d[s]%2==0
                                                    for d in (good,bad) for s in SHAMS) and
             all(good[s]+bad[s]<=256 for s in SHAMS),"actual_realized_norm_dose_counts")
        eligible=all(good[s]==256 and bad[s]==0 for s in SHAMS)
        prefix_count=4*8*33*site[1] if eligible else 0
        need(type(row["geometry_eligible"]) is bool and row["geometry_eligible"]==eligible and
             row["earlier_prefix_snapshot_row_matches"]==dict.fromkeys(ARMS,prefix_count),
             "exact_eligible_dose_and_same_prefix_record_counts")
        usable[tag]=eligible
    return usable


def archive(e,core,path,tag,p,ranks):
    shape=(*ranks,COUNT,2,2)
    spec={statistic:{"dtype":dt,"shape":list(shape+((2,) if statistic=="menu_logits" else ()))}
          for statistic,dt in core.STATS.items()}
    fields(p,{"file":tag+".private.npz","arrays":spec},{"bytes","sha256"},"exact_compact_array_manifest")
    need(type(p["bytes"]) is int and 0<p["bytes"]<=32768 and pin(p["sha256"]),"bounded_exact_npz_byte_count")
    raw=e.read(path/p["file"],p["sha256"],p["bytes"],owner=True)
    need(len(raw)==p["bytes"],"actual_compact_archive_byte_count")
    with zipfile.ZipFile(BytesIO(raw)) as zipped:
        items=zipped.infolist()
        need(len(items)==3 and set(x.filename for x in items)=={k+".npy" for k in spec} and
             all(x.compress_type==zipfile.ZIP_STORED and x.file_size<=16384 for x in items),
             "exact_bounded_plain_npz_members")
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        frame={k:data[k] for k in spec}
    for k,x in frame.items():
        need(x.dtype==np.dtype(spec[k]["dtype"]) and list(x.shape)==spec[k]["shape"]
             and x.flags.c_contiguous and np.isfinite(x).all(),"complete_compact_score_layout")
    bits=frame["menu_logits"].view("<u4")
    need(sys.byteorder=="little" and not (bits & 0xffff).any() and
         ((frame["unrestricted_argmax"]>=0)&(frame["unrestricted_argmax"]<core.VOCAB)).all(),
         "finite_bf16_logits_and_full_argmax_bounds")
    return frame


def verify_array_semantics(frame,menus,vocab):
    logits=frame["menu_logits"].astype(np.float64)
    arg=frame["unrestricted_argmax"]
    lse=frame["logsumexp"]
    left,right=logits[...,0],logits[...,1]
    in0=arg==menus[...,0]
    in1=arg==menus[...,1]
    need(not np.any(in0 & (left<right)) and not np.any(in1 & (right<=left)),"exact_observable_menu_argmax_ties")
    mx=np.maximum(left,right)
    floor=np.logaddexp(left,right)
    floor=np.where(in0|in1,floor,np.logaddexp(floor,mx))
    ceil=mx+np.log(vocab)
    tiny=1e-12
    need((lse>=floor-tiny).all() and ((~(in0|in1))|(lse<=ceil+tiny)).all(),
         "full_vocab_logsumexp_consistent_with_sealed_menu")


def blind(e,core,args,lock):
    e.authorize_previous(e.parse(e.read(args.prior_grade,args.prior_grade_sha256,131072)),lock)
    score=e.parse(e.read(args.scores/"score.safe.json",args.score_sha256,65536,owner=True))
    tech=e.parse(e.read(args.scores/"technical.safe.json",args.technical_sha256,65536,owner=True))
    common={"study":lock["study"],"role":"nomination","stage_sha256":E586,"run_lock_sha256":e.LOCK,
            "e585_protocol_sha256":lock["e585_protocol_sha256"],"e587_protocol_sha256":lock["e587_protocol_sha256"],
            "e587_stage_sha256":E587,"e568_stage_sha256":lock["e568_stage_sha256"],
            "e579_grade_sha256":args.prior_grade_sha256,"worker_receipt_sha256":args.worker_receipt_sha256,
            "prompt_sha256":args.prompt_sha256,"identity_roster_sha256":lock["e587_nomination_identity_sha256"],
            "families":COUNT,"panel_order":list(PANELS),"world_order":[0,1],"arm_order":list(ARMS),
            "site_order":[list(x) for x in SITES],"model_identifier":"meta-llama/Meta-Llama-3-8B-Instruct",
            "model_revision":"uf-hpg-2024-04-19","runtime":RUNTIME,"backend":"forced-SDPA-MATH-BF16-stock-2D",
            "keys_opened":False,"assessment_opened":False}
    fixed={"status":"sealed-nomination-sufficient-statistics","technical_sha256":args.technical_sha256,
           "candidate_column_order":"ascending-token-id","unrestricted_argmax_tie":"smallest-token-id",
           "normalizer":"complete-vocabulary FP64 shifted logsumexp","full_vocab_or_donor_bytes_archived":False}
    fields(score,common|fixed,{"baseline","site_scores","site_dispositions","elapsed_seconds","peak_reserved_bytes"},
           "exact_complete_nominated_scores_receipt")
    eligible=technical(e,core,lock,common,tech)
    names={s for s,v in eligible.items() if v}
    need(type(score["elapsed_seconds"]) in (int,float) and isfinite(score["elapsed_seconds"]) and
         0<score["elapsed_seconds"]<=lock["app_max_seconds"] and type(score["peak_reserved_bytes"]) is int and
         tech["technical_peak_reserved_bytes"]<=score["peak_reserved_bytes"]<=tech["cuda_reserved_cap_bytes"],
         "scored_scope_resource_receipt")
    need(type(score["site_scores"]) is dict and set(score["site_scores"])==names and
         score["site_dispositions"]=={s:"scored" if v else "geometry-ineligible" for s,v in eligible.items()},
         "every_candidate_completed_or_predeclared_geometry_ineligible")
    owner_directory(args.scores,{"score.safe.json","technical.safe.json","baseline.private.npz"}|{s+".private.npz" for s in names})
    baseline=archive(e,core,args.scores,"baseline",score["baseline"],())
    frames={name:archive(e,core,args.scores,name,score["site_scores"][name],(3,)) for name in sorted(names)}
    tokens,src=e.source(args,lock,args.prior_grade_sha256,np)
    menus=np.sort(tokens[:,:,:,[45,47]],axis=-1)
    verify_array_semantics(baseline,menus,core.VOCAB)
    for frame in frames.values():
        verify_array_semantics(frame,menus,core.VOCAB)
    return score,tech,baseline,frames,tokens,menus,src


def original_plan():
    def ordered(values,kind):
        return sorted(values,key=lambda i:(sha(f"kam-e556-{kind}-v1|{i}".encode("ascii")),i))
    queue=ordered(range(COUNT),"cell")
    plan={}
    for i,cell in enumerate(product((0,1),repeat=3)):
        members=ordered(queue[8*i:8*(i+1)],"orient")
        for bit in (0,1):
            group=ordered(members[bit*4:bit*4+4],"shuffle")
            plan.update({slot:(cell,bit,j<2) for j,slot in enumerate(group)})
    return plan


def owner_labels(e,owner,args,source,history,registration,roster,menus):
    owner_directory(args.owner,{"key.safe.json","keys.owner.jsonl"})
    receipt=e.parse(e.read(args.owner/"key.safe.json",args.owner_receipt_sha256,16384,owner=True))
    known={k:source[k] for k in ("study","scope","source_lock_sha256","stage_sha256",
                                "e585_protocol_sha256","e579_relay_grade_sha256")}
    fields(receipt,known|{"worker_receipt_sha256":args.worker_receipt_sha256,
                          "prompt_sha256":args.prompt_sha256,"allowed_worker_input":False},
           {"key_file"},"exact_local_owner_seal")
    key=receipt["key_file"]
    expected_bytes=sum(owner.OLD_KEYS.values())
    fields(key,{"rows":256,"bytes":expected_bytes},{"sha256"},"exact_joined_original_owner_key_shape")
    raw=e.read(args.owner/"keys.owner.jsonl",key["sha256"],expected_bytes,owner=True)
    lines=owner.split_rows(raw,256)
    for q,panel in enumerate(PANELS):
        demux=b"".join(r for i,(_,r) in enumerate(lines) if (i//2)%2==q)
        need(len(demux)==owner.OLD_KEYS[panel] and sha(demux)==history["e556_"+owner.LABELS[panel]+"_key_sha256"],
             "original_e556_demultiplexed_key_commitments")
    counts=Counter()
    plan=original_plan()
    truth=np.empty((COUNT,2,2),dtype=np.int64)
    for i in range(COUNT):
        cell,orientation,shuffle=plan[i]
        requested,presentation,menu_order=cell
        expected_id=sha(f"kam-e556-family-v1|{i}".encode("ascii"))
        counts[cell]+=1
        for q,panel in enumerate(PANELS):
            for w in (0,1):
                k=lines[4*i+2*q+w][0]
                fixed={"family":expected_id,"panel":panel,"world":w,"cell":list(cell),
                       "candidate_ids_ascending":menus[i,q,w].tolist()}
                fields(k,fixed,KEY_FIELDS-set(fixed),"independent_source_draw_and_owner_target_identity")
                tok=roster[i,q,w]
                logical_codes=(int(tok[[45,47][menu_order]]),int(tok[[45,47][menu_order^1]]))
                assigned={int(tok[drawer]):int(tok[code]) for drawer,code in ((16,12),(26,22))}
                physical_slot=requested^q^presentation
                query_expected=int(tok[[16,26][physical_slot]])
                expect_first=logical_codes[orientation^w^presentation]
                expect_second=logical_codes[orientation^w^presentation^1]
                want=assigned[query_expected]
                other=next(p for p in logical_codes if p!=want)
                need(len(assigned)==2 and int(tok[39])==query_expected and int(tok[12])==expect_first and
                     int(tok[22])==expect_second and type(k["true_token_id"]) is type(k["other_token_id"]) is
                     type(k["shuffled_true_token_id"]) is int and (k["true_token_id"],k["other_token_id"],
                     k["shuffled_true_token_id"])==(want,other,other if shuffle else want),
                     "frozen_query_drawer_code_orientation_and_shuffle_attestation")
                truth[i,q,w]=want
    need(registration["cell_axis_order"]==["requested_drawer","presentation_order","menu_order"] and
         len(counts)==8 and set(counts.values())=={8},"all_historical_balance_cells_preserved")
    need(np.all(truth[:,:,0]!=truth[:,:,1]) and np.array_equal(truth[:,0],truth[:,1,::-1]) and
         np.all((truth==menus[...,0])|(truth==menus[...,1])),"both_worlds_and_complementary_query_truths")
    return truth


def canonical(frame,menu,truth):
    choose0=truth[:,:,0,None]==menu[:,:,:,0]
    return [[[Fraction(float(row[0]))-Fraction(float(row[1])) if choose0[i,q,w] else
              Fraction(float(row[1]))-Fraction(float(row[0]))
              for w,row in enumerate(frame["menu_logits"][i,q])]
                for q in range(2)] for i in range(COUNT)]


def means(rows):
    return [sum(row[q] for row in rows)/len(rows) for q in range(2)]


def average(rows):
    return sum(map(sum,rows))/(2*len(rows))


def magnitudes(rows):
    return {"mean_logits":float(average(rows)),"mean_exact":str(average(rows)),
            "by_query":{label:{"mean_logits":float(m),"mean_exact":str(m)}
                        for label,m in zip(PANELS,means(rows),strict=True)}}


def view_diagnostics(frame,goal,signs):
    labels=frame["unrestricted_argmax"]
    has_win=labels==goal
    probability=np.exp(frame["menu_logits"].astype(np.float64)-frame["logsumexp"][...,None]).sum(axis=-1)
    exact=np.asarray([[[v>0 for v in row] for row in fam] for fam in signs],np.bool_)
    ties=np.asarray([[[v==0 for v in row] for row in fam] for fam in signs],np.bool_)
    host=[]
    for q,p in enumerate(PANELS):
        host.append((p,{"strict_both_worlds":int(exact[:,q].all(axis=-1).sum()),
                        "strict_views":int(exact[:,q].sum()),"tied_views":int(ties[:,q].sum()),
                        "full_vocab_exact_views":int(has_win[:,q].sum()),
                        "mean_roster_probability":fsum(probability[:,q].ravel())/(COUNT*2),
                        "mean_goal_oriented_margin_logits":float(sum(sum(fam[q]) for fam in signs)/(COUNT*2))}))
    return {"strict_all_four":int(exact.all(axis=(1,2)).sum()),"ties":int(ties.sum()),
            "full_vocab_exact_all_four":int(has_win.all(axis=(1,2)).sum()),
            "by_query":dict(host)},exact.all(axis=(1,2))


def stock_metrics(baseline,menu,truth):
    f=canonical(baseline,menu,truth)
    signs=[[(x[0],-x[1]) for x in fam] for fam in f]
    report,_=view_diagnostics(baseline,truth,signs)
    return report,f


def score_edited(f,frame,menu,truth):
    edits=canonical(frame,menu,truth)
    mag=[]
    for stock,patched in zip(f,edits,strict=True):
        row=[]
        for (f00,f11),(f01,f10) in zip(stock,patched,strict=True):
            m=(f00-f01+f10-f11)/2
            h=(f00+f01-f10-f11)/2
            interaction=f00-f01-f10+f11
            need(f00-f11==m+h,"exact_dyadic_M_H_sum_identity")
            row.append((m,h,interaction))
        mag.append(row)
    m,h,i=([tuple(row[q][j] for q in range(2)) for row in mag] for j in range(3))
    donor_signs=[[(y[0]*-1,y[1]) for y in x] for x in edits]
    readout,strict=view_diagnostics(frame,truth[:,:,::-1],donor_signs)
    return {"M":magnitudes(m),"H":magnitudes(h),"I":magnitudes(i),"donor_follow":readout},m,strict


def differences(a,b):
    return [tuple(x-y for x,y in zip(left,right,strict=True)) for left,right in zip(a,b,strict=True)]


def summarize(core,tech,baseline,frames,menu,truth):
    stock,f=stock_metrics(baseline,menu,truth)
    stock_pass=stock["strict_all_four"]>=48
    scores=[]
    all_sites={}
    for site in SITES:
        name=core.site_tag(site)
        measured=tech["site_checks"][name]
        doses={key:measured[key] for key in ("complete_host_views","captured_donor_query_bit_pairs","zero_active_delta_views",
                                             "matched_sham_views","nonfinite_sham_views","geometry_eligible",
                                             "earlier_prefix_snapshot_row_matches","sham_transform_sha256")}
        info={"site":list(site),"technical":doses,"scientific":None,
              "selection_eligible":False,"disposition":"geometry-ineligible" if name not in frames else "scored"}
        all_sites[name]=info
        if name not in frames:
            continue
        measurements={}; m={}; winners={}
        for j,arm in enumerate(ARMS):
            per={k:v[j] for k,v in frames[name].items()}
            measurements[arm],m[arm],winners[arm]=score_edited(f,per,menu,truth)
        delta={sham:differences(m["active"],m[sham]) for sham in SHAMS}
        advantages={sham:average(d) for sham,d in delta.items()}
        minimum=min(advantages.values())
        contrast_report={}
        for sham in SHAMS:
            first,sec=winners["active"],winners[sham]
            contrast_report[sham]={"M_difference":magnitudes(delta[sham]),
                                    "strict_all_four_active_only":int((first & ~sec).sum()),
                                    "strict_all_four_sham_only":int((~first & sec).sum()),
                                    "strict_all_four_both":int((first & sec).sum())}
        gates={"actual_technical_geometry":measured["geometry_eligible"],"stock_at_least_48":stock_pass,
               "mean_M_at_least_one":average(m["active"])>=1,
               "both_query_M_positive":all(v>0 for v in means(m["active"])),
               "above_both_shams":minimum>0}
        info["scientific"]={"arms":measurements,"active_minus_shams":contrast_report,"gates":gates,
                            "minimum_advantage_logits":float(minimum),"minimum_advantage_exact":str(minimum)}
        info["selection_eligible"]=all(gates.values())
        if info["selection_eligible"]:
            scores.append((minimum,site))
    if scores:
        advantage,chosen=min(scores,key=lambda x:(-x[0],x[1]))
        status="site-selected"
    else:
        chosen=advantage=None
        status="stock-floor-stop" if not stock_pass else "no-eligible-site"
    decision={"status":status,"selected_site":list(chosen) if chosen else None,
              "selected_site_tag":core.site_tag(chosen) if chosen else None,
              "minimum_advantage_logits":float(advantage) if advantage is not None else None,
              "minimum_advantage_exact":str(advantage) if advantage is not None else None,
              "eligible_site_count":len(scores),"stock_all_four":stock["strict_all_four"],"stock_floor":48,"stock_passed":stock_pass}
    return decision,stock,all_sites


def grade(e,core,owner,lock,history,registration,scope,args):
    score,tech,base,frames,tokens,menus,src=blind(e,core,args,lock)
    labels=owner_labels(e,owner,args,src,history,registration,tokens,menus)
    decision,stock,sites=summarize(core,tech,base,frames,menus,labels)
    return {**scope,"study":STUDY,"status":"nomination-grade-complete","role":"nomination","families":COUNT,"views":4*COUNT,
            "e586_stage_sha256":E586,"e586_score_sha256":args.score_sha256,"e586_technical_sha256":args.technical_sha256,
            "e587_stage_sha256":E587,"e587_worker_receipt_sha256":args.worker_receipt_sha256,
            "e587_owner_receipt_sha256":args.owner_receipt_sha256,"e587_prompt_sha256":args.prompt_sha256,
            "e579_grade_sha256":args.prior_grade_sha256,"all_compact_arrays_authenticated_before_owner_key":True,
            "independent_owner_draw_attested":True,"assessment_opened":False,"model_executed":False,"raw_rows_emitted":False,
            "stock":stock,"sites":sites,"decision":decision}


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("e586-stage","e587-stage","scores","worker","owner","prior-grade","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("stage-sha256","score-sha256","technical-sha256","worker-receipt-sha256","prompt-sha256",
                 "owner-receipt-sha256","prior-grade-sha256"):
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    try:
        out=a.output
        need(out.is_absolute() and out.parent.resolve(strict=True)==out.parent and not out.exists() and not out.is_symlink(),
             "fresh_local_nomination_output")
        meta=out.parent.stat()
        need(meta.st_uid==os.geteuid() and not meta.st_mode&0o077,"owner_local_nomination_output_parent")
        ancestors=stages(a.e586_stage,a.e587_stage,a.stage_sha256)
        doc=grade(*ancestors,a)
        print(ancestors[0].write_private(out,ancestors[0].binary(doc)))
    except (TypeError,ValueError,KeyError,OSError,ImportError,zipfile.BadZipFile,OverflowError):
        raise SystemExit("e592-independent-nomination-authentication-stop") from None


if __name__=="__main__":
    main()

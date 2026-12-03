"""Generated-only E592 artifact lineage, independently checked contrasts and stops."""
from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np

import grade_e592 as n


def replace(path,raw):
    path.write_bytes(raw)
    path.chmod(0o600)
    return n.sha(raw)


def refuse(fn,reason):
    try:
        fn()
    except ValueError as e:
        assert str(e)==reason,str(e)
    else:
        raise AssertionError(reason)


def historic_source(e,core,owner,lock,history,reg,root):
    renderer_path=owner.HERE/"inherited_e556_renderer.py"
    spec=spec_from_file_location("e592_fixture_independent_historical",renderer_path)
    renderer=module_from_spec(spec)
    spec.loader.exec_module(renderer)
    official=renderer.control_plan(64)
    assert n.original_plan()==official
    prompts,keys=[],[]
    for i in range(64):
        cell,orientation,shuffle=official[i]
        requested,presentation,menu_order=cell
        orig=(55,67) if i%2 else (67,55)
        drawers=(1123+i,1526+i)
        for q,panel in enumerate(n.PANELS):
            for w in range(2):
                tok=[4]*58
                tok[0]=128000
                assignments=(orig[orientation^w],orig[orientation^w^1])
                tok[12],tok[22]=assignments[presentation],assignments[presentation^1]
                tok[16],tok[26]=drawers[presentation],drawers[presentation^1]
                tok[45],tok[47]=orig[menu_order],orig[menu_order^1]
                tok[39]=drawers[requested^q]
                true,other=assignments[requested^q],assignments[requested^q^1]
                identity={"family":n.sha(f"kam-e556-family-v1|{i}".encode()),"panel":panel,"world":w}
                prompts.append(identity|{"tokens":tok,"text":"generated fixture",**core.GEOM})
                keys.append(identity|{"candidate_ids_ascending":sorted(orig),"true_token_id":true,"other_token_id":other,
                                      "cell":list(cell),"shuffled_true_token_id":other if shuffle else true})
    draws=(root/"worker",root/"owner")
    for d in draws:
        d.mkdir(mode=0o700)
    part=tuple(map(e.binary,prompts))
    kpart=tuple(map(e.binary,keys))
    for q,panel in enumerate(n.PANELS):
        p=b"".join(r for i,r in enumerate(part) if (i//2)%2==q)
        k=b"".join(r for i,r in enumerate(kpart) if (i//2)%2==q)
        ref=owner.LABELS[panel]
        lock["e556_"+ref+"_prompts_sha256"]=n.sha(p)
        history["e556_"+ref+"_key_sha256"]=n.sha(k)
        owner.OLD_KEYS[panel]=len(k)
    raw=b"".join(part)
    kr=b"".join(kpart)
    lock["nomination_prompt_bytes"]=len(raw)
    prompt_pin=replace(draws[0]/"prompts.owner.jsonl",raw)
    key_pin=replace(draws[1]/"keys.owner.jsonl",kr)
    grade=n.sha(b"generated later prior placeholder")
    stub={"study":owner.STUDY,"scope":"nomination","source_lock_sha256":lock["e587_source_lock_sha256"],
          "stage_sha256":n.E587,"e585_protocol_sha256":lock["e587_protocol_sha256"],"e579_relay_grade_sha256":grade}
    pack=stub|{"e556_pilot_receipt_sha256":history["e556_pilot_receipt_sha256"],
          "e556_factual_prompt_sha256":lock["e556_factual_prompts_sha256"],
          "e556_wrong_drawer_prompt_sha256":lock["e556_wrong_drawer_prompts_sha256"],
          "identity_roster_sha256":lock["e587_nomination_identity_sha256"],"families":64,"families_per_cell":8,
          "panel_order":list(n.PANELS),"world_order":[0,1],"geometry":core.GEOM,"tokenizer":reg["tokenizer"],
          "assessment_families_reserved":128,"worker_has_owner_key":False,"model_executed":False,
          "prompt_file":{"sha256":prompt_pin,"bytes":len(raw),"rows":256}}
    wp=replace(draws[0]/"nomination.safe.json",e.binary(pack))
    op=stub|{"worker_receipt_sha256":wp,"prompt_sha256":prompt_pin,
             "key_file":{"sha256":key_pin,"bytes":len(kr),"rows":256},"allowed_worker_input":False}
    owner_pin=replace(draws[1]/"key.safe.json",e.binary(op))
    g={"study":lock["e579_study"],"status":"graded-seven-arm-assessment","stage_sha256":lock["e579_stage_sha256"],
       "grade_lock_sha256":lock["e579_grade_lock_sha256"],"e578_score_sha256":lock["e578_score_sha256"],
       "e578_technical_sha256":lock["e578_technical_sha256"],"backend":"forced-SDPA-MATH-BF16","technical_pass":True,
       "full_active_independent_bitwise_pairs":128,"true_drawer_attestation_rows":256,"model_executed":False,
       "all_raw_arrays_authenticated_before_owner_access":True,
       "decision":{"pass":True,"prespecified_direct_mean_floor_logits":1.0,"direct_mean_floor_met":True,
                   "strictly_positive_paired_95_lower_endpoint":True,"full_active_exact_null_families":128,
                   "paired_mean_logits":2.0,"paired_95_percentile_interval_logits":[1.5,2.5]}}
    prior=root/"prior.safe.json"
    gp=replace(prior,e.binary(g))
    # Bind the newly secret-free generated predecessor hash to both synthetic reports.
    pack["e579_relay_grade_sha256"]=op["e579_relay_grade_sha256"]=gp
    wp=replace(draws[0]/"nomination.safe.json",e.binary(pack))
    op["worker_receipt_sha256"]=wp
    owner_pin=replace(draws[1]/"key.safe.json",e.binary(op))
    args=SimpleNamespace(worker=draws[0],owner=draws[1],prompt_sha256=prompt_pin,worker_receipt_sha256=wp,
                         owner_receipt_sha256=owner_pin,prior_grade=prior,prior_grade_sha256=gp,scores=root/"scores")
    truth=np.asarray([r["true_token_id"] for r in keys],np.int64).reshape(64,2,2)
    return args,prompts,keys,truth


def statistics(core,menus,truth,columns):
    frame=core.score_store(np)
    for i in range(64):
        for q in (0,1):
            for w in (0,1):
                m=columns[i,q,w]
                ascending=menus[i,q,w]
                a, b=(m,0) if ascending[0]==truth[i,q,0] else (0,m)
                frame["menu_logits"][i,q,w] = a,b
                if (i+q+w)%4==0:
                    arg=80
                    lse=float(np.logaddexp(np.logaddexp(a,b),max(a,b)+1))
                else:
                    arg=int(ascending[int(a<b)])
                    lse=float(np.logaddexp(a,b))
                frame["unrestricted_argmax"][i,q,w]=arg
                frame["logsumexp"][i,q,w]=lse
    return frame


def tech_rows(core):
    rows={}
    for j,site in enumerate(n.SITES):
        val=sha256()
        for i in range(64):
            for sham in n.SHAMS:
                p,z=core.draw(np,i,site,sham)
                val.update(p.tobytes())
                val.update(z.tobytes())
        assert val.hexdigest()==n.expected_transform(site)
        eligible=j<3
        row={"site":list(site),"capture_only_exact_full_vocab_rows":32,"own_world_noop_exact_full_vocab_rows":32,
             "unchanged_off_site_input_checks_on_every_edited_call":True,"complete_host_views":256,
             "captured_donor_query_bit_pairs":128,"zero_active_delta_views":0,
             "matched_sham_views":{"global-signed":256,"block":256 if eligible else 254},
             "nonfinite_sham_views":dict.fromkeys(n.SHAMS,0),"sham_transform_sha256":val.hexdigest(),
             "geometry_eligible":eligible,"earlier_prefix_snapshot_row_matches":dict.fromkeys(n.ARMS,8*4*33*site[1] if eligible else 0)}
        rows[core.site_tag(site)]=row
    return rows


def run(arguments):
    e,core,owner,lock,history,registration,scope=n.stages(arguments.e586_stage,arguments.e587_stage)
    with tempfile.TemporaryDirectory(prefix="e592-fixture-") as d:
        root=Path(d).resolve()
        a,prompt,keys,truth=historic_source(e,core,owner,lock,history,registration,root)
        tokens=core.token_grid(np,prompt)
        menus=np.sort(tokens[:,:,:,[45,47]],axis=-1)
        broadcast=lambda pair:np.broadcast_to(np.asarray(pair),(64,2,2)).copy()
        stock=statistics(core,menus,truth,broadcast((2,-2)))
        global_sham=statistics(core,menus,truth,broadcast((1,-1)))
        block=statistics(core,menus,truth,broadcast((0,0)))
        act=statistics(core,menus,truth,broadcast((-3,3)))
        act_bad_values=broadcast((-3,3))
        act_bad_values[:,1]=3,-3
        bad_query=statistics(core,menus,truth,act_bad_values)
        join=lambda x,y,z:{key:np.stack([b[key] for b in (x,y,z)]) for key in x}
        case=[join(act,global_sham,block)]*2+[join(bad_query,global_sham,block)]
        a.scores.mkdir(mode=0o700)
        site_rows=tech_rows(core)
        tags=list(site_rows)[:3]
        common={"study":lock["study"],"role":"nomination","stage_sha256":n.E586,"run_lock_sha256":e.LOCK,
                "e585_protocol_sha256":lock["e585_protocol_sha256"],"e587_protocol_sha256":lock["e587_protocol_sha256"],
                "e587_stage_sha256":n.E587,"e568_stage_sha256":lock["e568_stage_sha256"],
                "e579_grade_sha256":a.prior_grade_sha256,"worker_receipt_sha256":a.worker_receipt_sha256,
                "prompt_sha256":a.prompt_sha256,"identity_roster_sha256":lock["e587_nomination_identity_sha256"],
                "families":64,"panel_order":list(n.PANELS),"world_order":[0,1],"arm_order":list(n.ARMS),
                "site_order":[list(x) for x in n.SITES],"model_identifier":"meta-llama/Meta-Llama-3-8B-Instruct",
                "model_revision":"uf-hpg-2024-04-19","runtime":n.RUNTIME,"backend":"forced-SDPA-MATH-BF16-stock-2D",
                "keys_opened":False,"assessment_opened":False}
        t=common|{"status":"technical-pass","full_vocab_arrays_archived":False,"tf32":False,"prelayer_edit_width":4096,
                  "first_eight_nomination_indices":list(range(8)),"nohook_first_eight_full_vocab_rows":32,
                  "snapshot_flag_full_vocab_rows":32,"pristine_reload_full_vocab_rows":32,
                  "stock_recorder_confined_to_technical_object":True,"cuda_reserved_cap_bytes":101_973_819_392,
                  "technical_peak_reserved_bytes":10_000_000_000,"site_checks":site_rows}
        a.technical_sha256=replace(a.scores/"technical.safe.json",e.binary(t))
        c=common|{"status":"sealed-nomination-sufficient-statistics","technical_sha256":a.technical_sha256,
           "candidate_column_order":"ascending-token-id","unrestricted_argmax_tie":"smallest-token-id",
           "normalizer":"complete-vocabulary FP64 shifted logsumexp","full_vocab_or_donor_bytes_archived":False,
           "baseline":e.array_file(np,a.scores/"baseline.private.npz",stock,()),
           "site_scores":{tag:e.array_file(np,a.scores/(tag+".private.npz"),data,(3,)) for tag,data in zip(tags,case,strict=True)},
           "site_dispositions":{k:"scored" if k in tags else "geometry-ineligible" for k in site_rows},
           "elapsed_seconds":20.5,"peak_reserved_bytes":10_000_000_000}
        a.score_sha256=replace(a.scores/"score.safe.json",e.binary(c))
        grade=lambda:n.grade(e,core,owner,lock,history,registration,scope,a)
        r=grade()
        d0=r["decision"]
        assert d0=={"status":"site-selected","selected_site":[8,23],"selected_site_tag":tags[0],"minimum_advantage_logits":3.,
                    "minimum_advantage_exact":"3","eligible_site_count":2,"stock_all_four":64,"stock_floor":48,"stock_passed":True}
        assert r["sites"][tags[0]]["scientific"]["arms"]["active"]["donor_follow"]["strict_all_four"]==64
        assert r["sites"][tags[0]]["scientific"]["arms"]["block"]["donor_follow"]["ties"]==256
        assert not r["sites"][tags[2]]["scientific"]["gates"]["both_query_M_positive"]
        assert [r["sites"][tag]["scientific"] is None for tag in list(site_rows)[3:]].count(True)==9

        thin=broadcast((2,-2))
        thin[:17]=0
        below=statistics(core,menus,truth,thin)
        dec,_,_=n.summarize(core,t,below,dict(zip(tags,case,strict=True)),menus,truth)
        assert dec["status"]=="stock-floor-stop" and dec["stock_all_four"]==47 and dec["selected_site"] is None
        at_floor=broadcast((2,-2))
        at_floor[:16]=0
        borderline=statistics(core,menus,truth,at_floor)
        dec,_,_=n.summarize(core,t,borderline,dict(zip(tags,case,strict=True)),menus,truth)
        assert dec["status"]=="site-selected" and dec["stock_all_four"]==48
        dec,_,_=n.summarize(core,t,stock,{tags[2]:case[2]},menus,truth)
        assert dec["status"]=="no-eligible-site"
        custom_stock=statistics(core,menus,truth,broadcast((3,-1)))
        custom_edit=statistics(core,menus,truth,broadcast((-2,.5)))
        _,f=n.stock_metrics(custom_stock,menus,truth)
        sample,_,_=n.score_edited(f,custom_edit,menus,truth)
        assert [Fraction(sample[k]["mean_exact"]) for k in ("M","H","I")]==[Fraction(13,4),Fraction(3,4),Fraction(7,2)]

        owner_path=a.owner
        a.owner=root/"must-not-open"
        late=a.scores/(tags[-1]+".private.npz")
        old=late.read_bytes()
        replace(late,old[:-1]+bytes([old[-1]^1]))
        refuse(grade,"e586-exact-authenticated-file")
        replace(late,old)
        old_temp=deepcopy(t)
        old_temp["site_checks"][tags[0]]["matched_sham_views"]["block"]=254
        origscore=a.score_sha256
        origtech=a.technical_sha256
        a.technical_sha256=replace(a.scores/"technical.safe.json",e.binary(old_temp))
        a.score_sha256=replace(a.scores/"score.safe.json",e.binary(c|{"technical_sha256":a.technical_sha256}))
        refuse(grade,"e592-exact_eligible_dose_and_same_prefix_record_counts")
        assert replace(a.scores/"technical.safe.json",e.binary(t))==origtech
        assert replace(a.scores/"score.safe.json",e.binary(c))==origscore
        a.score_sha256,a.technical_sha256=origscore,origtech
        for field,value in (("cuda_reserved_cap_bytes",lock["max_cuda_reserved_bytes"]+1),
                            ("technical_peak_reserved_bytes",t["cuda_reserved_cap_bytes"]+1)):
            bad=t|{field:value}
            a.technical_sha256=replace(a.scores/"technical.safe.json",e.binary(bad))
            a.score_sha256=replace(a.scores/"score.safe.json",e.binary(c|{"technical_sha256":a.technical_sha256}))
            refuse(grade,"e592-technical_reserved_requirement")
        a.technical_sha256=replace(a.scores/"technical.safe.json",e.binary(t))
        a.score_sha256=replace(a.scores/"score.safe.json",e.binary(c|{"peak_reserved_bytes":t["cuda_reserved_cap_bytes"]+1}))
        refuse(grade,"e592-scored_scope_resource_receipt")
        a.score_sha256=replace(a.scores/"score.safe.json",e.binary(c))
        a.owner=owner_path
        keys[0]["shuffled_true_token_id"]=keys[0]["other_token_id"] if keys[0]["shuffled_true_token_id"]==keys[0]["true_token_id"] else keys[0]["true_token_id"]
        kr=tuple(map(e.binary,keys))
        row=e.parse((a.owner/"key.safe.json").read_bytes())
        row["key_file"]["sha256"]=replace(a.owner/"keys.owner.jsonl",b"".join(kr))
        a.owner_receipt_sha256=replace(a.owner/"key.safe.json",e.binary(row))
        refuse(grade,"e592-original_e556_demultiplexed_key_commitments")
        for q,panel in enumerate(n.PANELS):
            history["e556_"+owner.LABELS[panel]+"_key_sha256"]=n.sha(b"".join(r for i,r in enumerate(kr) if (i//2)%2==q))
        refuse(grade,"e592-frozen_query_drawer_code_orientation_and_shuffle_attestation")
    return {"study":n.STUDY,"generated_only":True,"passed":True,"complete_families":64,"all_sites":12,
            "both_drawer_margins_and_exact_M_H_I":True,"tie_selects_earlier_site":True,
            "stock_and_no_eligible_stops_verified":True,"authenticates_all_compact_arrays_and_actual_dose_before_key":True,
            "independent_original_draw_orientation_and_shuffle_attestation":True,
            "smaller_effective_device_cap_and_three_cap_refusals":True}


def main():
    cli=ArgumentParser(description=__doc__)
    for p in ("e586-stage","e587-stage"):
        cli.add_argument("--"+p,type=Path,required=True)
    args=cli.parse_args()
    import json
    print(json.dumps(run(args),sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()

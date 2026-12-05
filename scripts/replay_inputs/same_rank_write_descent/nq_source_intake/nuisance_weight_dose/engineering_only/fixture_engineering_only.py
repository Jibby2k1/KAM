"""Generated restart, protected source admission, and scheduler custody controls."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import engineering_only as transfer
import scoring_role as custody


def pin(value):
    return sha256(value.encode()).hexdigest()


def failure(action, fragment, error_type=ValueError):
    try:
        action()
    except error_type as problem:
        assert fragment in str(problem), problem
    else:
        raise AssertionError("invalid coordinator case was admitted")


def generated_source():
    role = "engineering"
    lineage = {key:pin(key) for key in custody.LINEAGE}
    lineage.update(transfer.ORIGIN_PINS,role=role,tokenizer_sha256=custody.TOKENIZER,tokenizer_config_sha256=custody.TOKENIZER_CONFIG)
    wire = {"study":custody.TOKENS,**lineage,"rows":[]}
    ranges = {"study":custody.RANGES,**lineage,"rows":[]}
    labels = {"study":custody.ORIENTATION,**lineage,"rows":[]}
    for i in range(8):
        width=(2070 if i<4 else 4130)+i
        row={"id":pin(f"case{i}"),"width_band":custody.BANDS[i//4],"prompt_width":width}
        t=[*custody.HEADER,*([3]*(width-10)),*custody.TRAILER]
        t[8:10],t[14:16],t[20:22]=[5,6],[7,8],[9,10]
        sham=t[:14]+t[20:22]+t[16:]
        removed=t[:8]+t[20:22]+t[10:]
        wire["rows"].append(row | {"views":[sham,removed,t]})
        ranges["rows"].append(row | {"spans":[[8,10],[14,16],[20,22]],"receiver":width-6})
        labels["rows"].append(row | {"view_roles":["S","R","I"],"span_roles":["W","C","D"],"target":[3,5],
                                      "target_sha256":custody.target_digest([3,5])})
    ranges["wire_sha256"]=custody.file_digest(wire)
    labels.update(wire_sha256=custody.file_digest(wire),ranges_sha256=custody.file_digest(ranges))
    roles=tuple(zip(custody.FILES,(wire,ranges,labels),strict=True))
    material={"study":custody.SOURCE,**lineage,"articles":8,"articles_by_width":dict.fromkeys(custody.BANDS,4),
              "exact_source_case_and_geometry_replayed":8,"exact_native_donor_ranges_replayed":8,
              "max_native_input_length":4138,"native_input_limit":8192,"technical_violations":0,
              "only_selected_role_pointer_file_opened":True,"all_opened_shard_ranks_inside_28_to_45":True,
              "source_labels_owner_only":True,"predecessor_source_or_membership_opened":False,"previous_basis_data_opened":False,
              "prior_outcomes_opened":False,"target_labels_in_worker_wire":False,"model_run":False,"scoring_authorized":False,
              "artifacts_sha256":{key:custody.file_digest(value) for key,value in roles}}
    for name, value in roles: assert custody.file_digest(value)==material["artifacts_sha256"][name]
    return roles,material


def verify_roles(parent):
    origin_role=parent/"engineering-91"
    stage=parent/"score"
    journal=parent/"control"
    for item in (origin_role,stage,journal,origin_role/"worker",origin_role/"owner",stage/"results",stage/"logs"):
        item.mkdir(mode=0o700)
    for name,value in generated_source()[0]:
        custody.write_once(origin_role/name,value)
    material=generated_source()[1]
    material_pin=custody.write_once(origin_role/"materialization.safe.json",material)
    pins=material["artifacts_sha256"]
    fields={"role":"engineering", "protocol_sha256":custody.PROTOCOL, "physics_sha256":custody.PHYSICS,
            "materialization_sha256":material_pin,"wire_sha256":pins[custody.FILES[0]],"ranges_sha256":pins[custody.FILES[1]],
            "owner_orientation_sha256":pins[custody.FILES[2]],"engineering_registry":None}
    auth=fields | {"study":custody.PROJECTION,"worker_stage_sha256":transfer.SCORE,"owner_target_projection_authorized":True}
    physics={"study":"kam-nq-evidence-specific-weight-geometry-v1","job_id":"54273233","physics_admitted":True,
             "private_issued_weight_sha256":custody.WEIGHT_TAPE,"selected_frobenius_radius":0.05,"score_or_prompt_opened":False}
    assert custody.admit_projection(auth,"engineering",material,material_pin,physics,None)
    result=transfer.prepare(stage,journal,"91",material_pin,origin_role,material,fields,auth,custody)
    scope=stage/"engineering-worker"
    assert set(p.name for p in scope.iterdir())==transfer.WORKER_FILES and not (stage/"evaluation-worker").exists()
    assert all(os.stat(p).st_mode&0o777==0o600 for p in scope.iterdir())
    assert not (scope/"orientation.private.json").exists()
    packet=custody.read_json(scope/"targets.private.json",result["target_packet_sha256"])
    assert len(packet["rows"])==8 and all(set(row)=={"id","target","view_roles"} for row in packet["rows"])
    # A routine restart cannot reopen the original owner orientation after the prepared commitment.
    (origin_role/"owner/orientation.private.json").rename(origin_role/"owner/orientation-retained.test")
    assert transfer.prepare(stage,journal,"91",material_pin,origin_role,material,fields,auth,custody)==result
    return stage,journal,result


class FakeScheduler:
    def __init__(self, events=None):
        self.events=events or {}
        self.names={}
        self.effects=[]
        self.pending_accounts=set()
        self.sequence=931100
        self.interrupt=False

    def invoke(self, args, **unused):
        if "--test-only" in args:
            account=next(part.split("=",1)[1] for part in args if part.startswith("--account="))
            if account in self.pending_accounts:
                raise ValueError("fixture account unavailable")
            return "forecast only"
        assert args[0]=="sbatch"
        name=next(part.split("=",1)[1] for part in args if part.startswith("--job-name="))
        account=next(part.split("=",1)[1] for part in args if part.startswith("--account="))
        self.sequence+=1
        number=str(self.sequence)
        self.effects.append((name,number,account))
        self.names[name]={number:account}
        if self.interrupt:
            self.interrupt=False
            raise InterruptedError("fixture disconnect after acceptance")
        return number+"\n"

    def discover(self,name,start,user):
        assert len(start)==10 and user=="fixture-owner"
        return self.names.get(name,{})


def verify_dispatch(stage,journal,prepared):
    scheduler=FakeScheduler()
    stable_clock=lambda: datetime(2026,12,4,tzinfo=timezone.utc)

    def submit(seed,route,preferred):
        return transfer.submit_slot(stage,journal,prepared,seed,route,preferred,"fixture-owner",custody,
                                    scheduler=scheduler.invoke,discover=scheduler.discover,clock=stable_clock)

    a=submit(*transfer.JOBS[0])
    assert submit(*transfer.JOBS[0])==a and len(scheduler.effects)==1
    scheduler.interrupt=True
    failure(lambda:submit(*transfer.JOBS[1]),"after acceptance",InterruptedError)
    name=transfer.job_name(prepared,*transfer.JOBS[1][:2])
    ghost=scheduler.names.pop(name)
    failure(lambda:submit(*transfer.JOBS[1]),"do not issue a duplicate")
    assert len(scheduler.effects)==2
    scheduler.names[name]=ghost
    b=submit(*transfer.JOBS[1])
    assert b["job_id"] in ghost and len(scheduler.effects)==2
    scheduler.pending_accounts.add("uf-dsi")
    c=submit(*transfer.JOBS[2])
    assert c["account"]=="joel.harley" and len(scheduler.effects)==3
    scheduler.pending_accounts.clear()
    for slot in transfer.JOBS[3:]: submit(*slot)
    assert len(scheduler.effects)==6
    return scheduler.effects


def verify_schedulers():
    transfer.cpu_completed("91",lambda _: "91|COMPLETED|0:0|uf-dsi|hpg-default|cpu=1,mem=16G\n")
    failure(lambda:transfer.cpu_completed("91",lambda _: "91|COMPLETED|0:0|uf-dsi|hpg-default|cpu=1,gres/gpu=1\n"),
            "UF-DSI CPU lineage")
    name="kam-fixture"
    def list_scheduler(args):
        return "91100|kam-fixture|uf-dsi|hpg-rtx6000"
    assert transfer.live_jobs(name,"2026-12-03","fixture-owner",list_scheduler)=={"91100":"uf-dsi"}


def verify_collect(stage,journal,prepared,effects):
    active=[f"{num}|RUNNING|0:0|{account}|hpg-rtx6000|cpu=4,gres/gpu=1" for _,num,account in effects]
    through=transfer.collect(stage,journal,prepared,custody,lambda _: "\n".join(active))
    assert through["complete"] is False and len(through["jobs"])==6
    stopped=active.copy();stopped[0]=stopped[0].replace("RUNNING","FAILED")
    failure(lambda:transfer.collect(stage,journal,prepared,custody,lambda _: "\n".join(stopped)),"terminal state FAILED")
    complete=[line.replace("RUNNING","COMPLETED") for line in active]
    for ((name,number,account),(seed,route,_)) in zip(effects,transfer.JOBS,strict=True):
        place=stage/"results"/f"engineering-{seed}-{route}-{number}"
        place.mkdir(mode=0o700)
        safe={"study":custody.ENGINEERING,"phase":"engineering","articles":8,"stage_sha256":transfer.SCORE,
              "protocol_sha256":custody.PROTOCOL,"physics_receipt_sha256":custody.PHYSICS,
              "weight_tape_sha256":custody.WEIGHT_TAPE,"native_precision":custody.NATIVE_PRECISION,
              "materialization_sha256":prepared["materialization_sha256"],"target_packet_sha256":prepared["target_packet_sha256"],
              "source_release_sha256":prepared["source_release_sha256"],"archived_weight_selected_radius":0.05,
              "owner_orientation_opened":False,"independent_holdout_opened":False,
              "individual_scores_exported":False,"scores_serialized":False,
              "seed":seed,"route":route,"job_id":number,"account":account,
              "technical":{"stock_parity_views":24,"issued_weight_views":144,"untouched_views":0,"native_b1_count":192,
                           "stock_up_output_and_vocab_exact":True,"frozen_model_and_routed_operands_exact":True,
                           "stock_vocab_words_aggregate_sha256":pin(f"generated vocab {seed} {route}")}}
        receipt=custody.write_once(place/"execution.safe.json",safe)
        transfer.save_raw(stage/"logs"/f"{name}-{number}.out",f"{receipt} execution.safe.json\n".encode())
    with patch.object(custody.subprocess, "check_output", return_value="\n".join(complete)):
        replaced=transfer.collect(stage,journal,prepared,custody,lambda _: "\n".join(complete))
    assert replaced["complete"] is True and len(replaced["registry"]["jobs"])==6


def main():
    os.umask(0o077)
    verify_schedulers()
    with TemporaryDirectory() as work:
        stage,journal,prepared=verify_roles(Path(work))
        effects=verify_dispatch(stage,journal,prepared)
        verify_collect(stage,journal,prepared,effects)
    print("Generated engineering target custody, restart adoption, ambiguity stop, account fallback and scheduler checks passed.")


if __name__=="__main__":
    main()

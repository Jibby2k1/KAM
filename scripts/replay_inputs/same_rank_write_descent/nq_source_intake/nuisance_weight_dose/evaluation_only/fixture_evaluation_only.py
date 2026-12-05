"""Invented exact evaluation role and digest-only sealed score handoff."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import engineering_only as engineering
import evaluation_only as evaluator
import scoring_role as custody


def pin(text):
    return sha256(text.encode()).hexdigest()


def fails(call, text, kind=ValueError):
    try:
        call()
    except kind as problem:
        assert text in str(problem), problem
    else:
        raise AssertionError("invalid evaluation coordinator case was admitted")


def role_source():
    lineage={field:pin(field) for field in custody.LINEAGE}
    lineage.update(evaluator.SOURCE,role="evaluation",tokenizer_sha256=custody.TOKENIZER,
                   tokenizer_config_sha256=custody.TOKENIZER_CONFIG)
    wire={"study":custody.TOKENS,**lineage,"rows":[]}
    ranges={"study":custody.RANGES,**lineage,"rows":[]}
    owner={"study":custody.ORIENTATION,**lineage,"rows":[]}
    widths=[]
    for index in range(24):
        width=(2070 if index<12 else 4130)+index
        widths.append(width)
        row={"id":pin(f"toy evaluation {index}"),"width_band":custody.BANDS[index//12],"prompt_width":width}
        intact=[*custody.HEADER,*([4]*(width-10)),*custody.TRAILER]
        intact[8:10],intact[15:17],intact[23:25]=[2,3],[5,6],[7,8]
        removed=intact[:8]+intact[23:25]+intact[10:]
        sham=intact[:15]+intact[23:25]+intact[17:]
        wire["rows"].append(row | {"views":[removed,sham,intact]})
        ranges["rows"].append(row | {"receiver":width-6,"spans":[[8,10],[15,17],[23,25]]})
        owner["rows"].append(row | {"view_roles":["R","S","I"],"span_roles":["W","C","D"],"target":[3,4],
                                     "target_sha256":custody.target_digest([3,4])})
    ranges["wire_sha256"]=custody.file_digest(wire)
    owner.update(wire_sha256=custody.file_digest(wire),ranges_sha256=custody.file_digest(ranges))
    artifacts=dict(zip(custody.FILES,(wire,ranges,owner),strict=True))
    material={"study":custody.SOURCE,**lineage,"articles":24,"articles_by_width":dict.fromkeys(custody.BANDS,12),
              "exact_source_case_and_geometry_replayed":24,"exact_native_donor_ranges_replayed":24,
              "max_native_input_length":max(widths)+1,"technical_violations":0,"native_input_limit":8192,
              "only_selected_role_pointer_file_opened":True,"all_opened_shard_ranks_inside_28_to_45":True,
              "source_labels_owner_only":True,"predecessor_source_or_membership_opened":False,"previous_basis_data_opened":False,
              "prior_outcomes_opened":False,"target_labels_in_worker_wire":False,"model_run":False,"scoring_authorized":False,
              "artifacts_sha256":{key:custody.file_digest(value) for key,value in artifacts.items()}}
    return artifacts,material


def registry_and_roles(root):
    origin=root/"materialized-generated"
    stage,journal=root/"scorer",root/"journal"
    for item in (origin,origin/"worker",origin/"owner",stage,stage/"results",stage/"logs",journal):
        item.mkdir(mode=0o700)
    registry={"engineering_materialization_sha256":evaluator.ENGINEERING_MATERIAL,
              "engineering_target_packet_sha256":evaluator.ENGINEERING_PACKET,
              "engineering_source_release_sha256":evaluator.ENGINEERING_RELEASE,"jobs":[]}
    eng_location=stage/"logs/engineering-control-54278340"
    eng_location.mkdir(mode=0o700)
    previous=[pin(f"engineering {i}") for i in range(6)]
    for index,(seed,route) in enumerate(custody.SLOTS):
        registry["jobs"].append({"seed":seed,"route":route,"job_id":str(840011+index),"account":"uf-dsi",
                                 "execution_sha256":previous[index]})
    intent=custody.write_once(eng_location/"engineering-registry.safe.json",registry)
    with patch.object(evaluator,"ENGINEERING_REGISTRY",intent):
        with patch.object(custody,"admit_engineering",return_value=previous) as guard:
            assert evaluator.load_registry(stage,engineering,custody)==(registry,previous)
            guard.assert_called_once_with(registry,engineering.SCORE,stage/"results")
    with patch.object(evaluator,"ENGINEERING_REGISTRY",pin("unauthorized")):
        fails(lambda:evaluator.load_registry(stage,engineering,custody),"registered seal")
    artifacts,material=role_source()
    for name,value in artifacts.items():
        custody.write_once(origin/name,value)
    source_pin=custody.write_once(origin/"materialization.safe.json",material)
    pins=material["artifacts_sha256"]
    fields={"role":"evaluation","protocol_sha256":custody.PROTOCOL,"physics_sha256":custody.PHYSICS,
            "materialization_sha256":source_pin,"wire_sha256":pins[custody.FILES[0]],"ranges_sha256":pins[custody.FILES[1]],
            "owner_orientation_sha256":pins[custody.FILES[2]],"engineering_registry":registry}
    auth=fields | {"study":custody.PROJECTION,"worker_stage_sha256":engineering.SCORE,"owner_target_projection_authorized":True}
    ready=evaluator.prepare(stage,journal,"86",origin,material,fields,auth,engineering,custody)
    assert ready["articles"]==24 and ready["allowed_role"]=="evaluation"
    scope=stage/"evaluation-worker"
    assert {p.name for p in scope.iterdir()}==engineering.WORKER_FILES
    assert not (stage/"engineering-worker").exists() and not (scope/"orientation.private.json").exists()
    packet=custody.read_json(scope/"targets.private.json",ready["target_packet_sha256"])
    assert len(packet["rows"])==24 and all(set(row)=={"id","target","view_roles"} for row in packet["rows"])
    (origin/"owner/orientation.private.json").rename(origin/"owner/retained.test")
    assert evaluator.prepare(stage,journal,"86",origin,material,fields,auth,engineering,custody)==ready
    return stage,journal,ready,previous


class Fake:
    def __init__(self):
        self.by_name={}
        self.submissions=[]
        self.unusable=set()
        self.interrupt=False

    def checked(self, args, **_):
        assert args[0]=="sbatch"
        account=next(part.split("=",1)[1] for part in args if part.startswith("--account="))
        name=next(part.split("=",1)[1] for part in args if part.startswith("--job-name="))
        if "--test-only" in args:
            require=account not in self.unusable
            if not require:
                raise ValueError("fixture denied")
            return "estimate only"
        number=str(890000+len(self.submissions))
        self.by_name[name]={number:account}
        self.submissions.append((name,number,account))
        if self.interrupt:
            self.interrupt=False
            raise InterruptedError("connector lost after submission")
        return number+"\n"

    def discover(self,name,start,user):
        assert user=="fixture-owner" and len(start)==10
        return self.by_name.get(name,{})


def fixture_dispatch(stage,journal,prepared):
    fake=Fake()
    clock=lambda:datetime(2026,12,4,tzinfo=timezone.utc)

    def submit(seed,route,which):
        return evaluator.submit_slot(stage,journal,prepared,seed,route,which,"fixture-owner",engineering,custody,
                                     scheduler=fake.checked,discover=fake.discover,clock=clock)

    prior=submit(*evaluator.JOBS[0])
    assert prior==submit(*evaluator.JOBS[0]) and len(fake.submissions)==1
    fake.interrupt=True
    fails(lambda:submit(*evaluator.JOBS[1]),"lost after submission",InterruptedError)
    second=evaluator.job_name(prepared,*evaluator.JOBS[1][:2])
    accepted=fake.by_name.pop(second)
    fails(lambda:submit(*evaluator.JOBS[1]),"do not issue a duplicate")
    assert len(fake.submissions)==2
    fake.by_name[second]=accepted
    assert submit(*evaluator.JOBS[1])["job_id"] in accepted and len(fake.submissions)==2
    fake.unusable={"joel.harley"}
    assert submit(*evaluator.JOBS[2])["account"]=="uf-dsi"
    fake.unusable.clear()
    for item in evaluator.JOBS[3:]: submit(*item)
    assert len(fake.submissions)==6
    return fake.submissions


def fixture_collect(stage,journal,prepared,previous,submissions):
    active=[f"{num}|RUNNING|0:0|{acct}|hpg-rtx6000|cpu=4,gres/gpu=1" for _,num,acct in submissions]
    call=lambda statuses:evaluator.collect(stage,journal,prepared,previous,engineering,custody,
                                           scheduler=lambda _:"\n".join(statuses))
    assert call(active)["complete"] is False
    broken=active.copy()
    broken[0]=broken[0].replace("RUNNING","FAILED")
    fails(lambda:call(broken),"terminal state FAILED")
    complete=[line.replace("RUNNING","COMPLETED") for line in active]
    last=None
    for (name,number,account),(seed,route,_) in zip(submissions,evaluator.JOBS,strict=True):
        out=stage/"results"/f"evaluation-{seed}-{route}-{number}"
        out.mkdir(mode=0o700)
        last=out/"scores.private.json"
        # A deliberately non-JSON payload establishes that the coordinator never decodes scores.
        opaque=f"\x00opaque synthetic tape for {number}\xff".encode("latin1")
        engineering.save_raw(last,opaque)
        expected={"study":evaluator.WORKER,"phase":"evaluation","job_id":number,"seed":seed,
                  "route":route,"account":account,"protocol_sha256":custody.PROTOCOL,"stage_sha256":engineering.SCORE,
                  "physics_receipt_sha256":custody.PHYSICS,"weight_tape_sha256":custody.WEIGHT_TAPE,
                  "model_receipt_sha256":evaluator.MODEL,"tokenizer_sha256":custody.TOKENIZER,
                  "tokenizer_config_sha256":custody.TOKENIZER_CONFIG,"engineering_receipt_sha256":previous,
                  "owner_orientation_opened":False,"independent_holdout_opened":False,"individual_scores_exported":False,
                  "scores_serialized":True,"native_precision":custody.NATIVE_PRECISION,"articles":24,
                  "articles_by_width":dict.fromkeys(custody.BANDS,12),"views":list(custody.VIEWS),
                  "edits":list(evaluator.EDITS),"archived_weight_selected_radius":0.05,
                  **{field:prepared[field] for field in ("materialization_sha256","source_release_sha256","wire_sha256",
                                                        "ranges_sha256","owner_orientation_sha256","target_packet_sha256")}}
        receipt=expected | {"tape_sha256":sha256(opaque).hexdigest(),
                           "technical":{"stock_parity_views":6,"issued_weight_views":432,"untouched_views":72,
                                        "native_b1_count":582,"stock_up_output_and_vocab_exact":True,
                                        "frozen_model_and_routed_operands_exact":True}}
        safe_pin=custody.write_once(out/"execution.safe.json",receipt)
        engineering.save_raw(stage/"logs"/f"{name}-{number}.out",f"{safe_pin} execution.safe.json\n".encode())
    report=call(complete)
    assert report["complete"] is True and report["registry"]["study"]==evaluator.GRADE_JOBS
    assert set(report["registry"])=={"study","score_stage_sha256","materialization_sha256",
                                     "source_release_sha256","target_packet_sha256","jobs"}
    assert all(set(row)=={"seed","route","job_id","account","execution_sha256","tape_sha256"} for row in report["registry"]["jobs"])
    assert call(complete)==report
    with last.open("ab") as f: f.write(b"changed")
    fails(lambda:call(complete),"private score tape bytes differ")


def main():
    os.umask(0o077)
    with TemporaryDirectory() as scratch:
        stage,journal,prepared,prior=registry_and_roles(Path(scratch))
        inventory=fixture_dispatch(stage,journal,prepared)
        fixture_collect(stage,journal,prepared,prior,inventory)
    print("Generated 24-article evaluation role, engineering gate, restart, private hash-only tapes and exact grade registry passed.")


if __name__=="__main__":
    main()

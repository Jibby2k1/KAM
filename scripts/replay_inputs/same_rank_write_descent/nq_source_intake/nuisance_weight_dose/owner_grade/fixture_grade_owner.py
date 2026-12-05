"""Invented exact CPU grade handoff, with no model, source or real receipts."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import grade_owner as owner
import grade_evidence_specific as score
import scoring_role as custody


def digest(message):
    return sha256(message.encode()).hexdigest()


def fails(action, reason):
    try:
        action()
    except ValueError as error:
        assert reason in str(error), error
    else:
        raise AssertionError("invalid sealed stage admitted")


def source():
    role = "evaluation"
    lineage = {name:digest(name) for name in custody.LINEAGE}
    lineage.update(role=role,tokenizer_sha256=custody.TOKENIZER,tokenizer_config_sha256=custody.TOKENIZER_CONFIG)
    wire = {"study":custody.TOKENS,**lineage,"rows":[]}
    ranges = {"study":custody.RANGES,**lineage,"rows":[]}
    labels = {"study":custody.ORIENTATION,**lineage,"rows":[]}
    width_list = []
    for index in range(24):
        width = (2100 if index < 12 else 4140)+index
        width_list.append(width)
        group = {"id":digest(f"fixture article {index}"),"width_band":custody.BANDS[index//12],"prompt_width":width}
        origin = list(custody.HEADER) + [3]*(width-10) + list(custody.TRAILER)
        origin[9:11], origin[15:17], origin[22:24] = [4,5], [6,7], [8,9]
        removed, sham = origin[:9]+origin[22:24]+origin[11:], origin[:15]+origin[22:24]+origin[17:]
        wire["rows"].append(group | {"views":[removed,origin,sham]})
        ranges["rows"].append(group | {"receiver":width-6,"spans":[[9,11],[15,17],[22,24]]})
        labels["rows"].append(group | {"view_roles":["R","I","S"],"span_roles":["W","C","D"],"target":[5,7],
                                       "target_sha256":custody.target_digest([5,7])})
    ranges["wire_sha256"] = custody.file_digest(wire)
    labels.update(wire_sha256=custody.file_digest(wire),ranges_sha256=custody.file_digest(ranges))
    material = {"study":custody.SOURCE,**lineage,"articles":24,"articles_by_width":dict.fromkeys(custody.BANDS,12),
                "exact_source_case_and_geometry_replayed":24,"exact_native_donor_ranges_replayed":24,
                "max_native_input_length":max(width_list)+1,"native_input_limit":8192,"technical_violations":0,
                "only_selected_role_pointer_file_opened":True,"all_opened_shard_ranks_inside_28_to_45":True,
                "source_labels_owner_only":True,"predecessor_source_or_membership_opened":False,"previous_basis_data_opened":False,
                "prior_outcomes_opened":False,"target_labels_in_worker_wire":False,"model_run":False,"scoring_authorized":False,
                "artifacts_sha256":dict(zip(custody.FILES,map(custody.file_digest,(wire,ranges,labels)),strict=True))}
    seal = custody.file_digest(material)
    targets = custody.prepare_packet(material,seal,wire,ranges,labels)
    release = {key:targets[key] for key in custody.PACKET_BINDINGS}
    release.update(study=custody.RELEASE,target_packet_sha256=custody.file_digest(targets),protocol_sha256=custody.PROTOCOL,
                   physics_sha256=custody.PHYSICS,scoring_authorized=True,engineering_registry={})
    return wire,ranges,labels,targets,material,release,[min(width_list),max(width_list)]


def score_rows(wire):
    exact = {}
    for direction in score.DIRECTIONS:
        positive, negative = [2.,2.,2.],[2.,2.,2.]
        if direction == "protected":
            positive[:2],negative[:2] = [1.9,1.9],[2.1,2.1]
        if direction == "sham":
            positive,negative = [1.92,1.92,1.9],[2.08,2.08,2.1]
        exact[direction+"-plus"] = {"nll":positive,"removed_kl":0.001}
        exact[direction+"-minus"] = {"nll":negative,"removed_kl":0.001}
    return [{"id":row["id"],"width_band":row["width_band"],"stock":[2.,2.,2.],
             "untouched":[3.,0.,4.],"edits":deepcopy(exact)} for row in wire["rows"]]


def stored_fixture(root):
    wire,ranges,labels,targets,material,release,widths = source()
    original,scope,results = (root/name for name in ("materialized-fixture","evaluation-worker","results"))
    for path in (original,scope,results,original/"worker",original/"owner"):
        path.mkdir(mode=0o700)
    for path,body in ((scope/"tokens.private.json",wire),(scope/"ranges.private.json",ranges),
                      (scope/"targets.private.json",targets),(scope/"materialization.safe.json",material),
                      (original/"materialization.safe.json",material),(original/"owner/orientation.private.json",labels)):
        custody.write_once(path,body)
    release_pin = custody.write_once(scope/"source-release.safe.json",release)
    registry = {"study":owner.JOBS,"score_stage_sha256":owner.SCORE_MANIFEST,"materialization_sha256":custody.file_digest(material),
                "source_release_sha256":release_pin,"target_packet_sha256":release["target_packet_sha256"],"jobs":[]}
    previous = [digest(f"engineering condition{i}") for i in range(6)]
    expected = owner.safe_expected(registry,release,previous)
    checkpoints = {seed:digest(f"authorized old fit {seed}") for seed in score.SEEDS}
    physics = {"six_conditions":{},"exact_attempt_diagnostics":{"0.05":{"passed_conditions":{}}}}
    records = score_rows(wire)
    receipts,safe_paths,tape_paths = [],[],[]
    for idx,(seed,route) in enumerate(custody.SLOTS):
        key = f"{seed}-{route}"
        job = {"seed":seed,"route":route,"job_id":str(861110+idx),"account":"uf-dsi"}
        path = results/f"evaluation-{key}-{job['job_id']}"
        path.mkdir(mode=0o700)
        stock_sha = digest(f"physical archived pair {seed}")
        physics["six_conditions"][key] = {"stock_weight_sha256":stock_sha}
        names = {direction:{"frobenius":0.05,"weight_sha256":digest(f"{key}:{direction}")} for direction in owner.EDITS}
        physics["exact_attempt_diagnostics"]["0.05"]["passed_conditions"][key] = {"by_signed_ray":names}
        tech = owner.REQUIRED_CHECKS | {"canary_prompt_widths":widths,"stock_vocab_words_aggregate_sha256":digest(f"stock {key}")}
        meta = expected | job | {"old_checkpoint_sha256":checkpoints[seed],"stock_weight_sha256":stock_sha,
                                  "physical_replay":names,"technical":tech}
        tape = path/"scores.private.json"; safe = path/"execution.safe.json"
        tape_pin = custody.write_once(tape,meta | {"study":owner.TAPE,"records":records})
        receipt = meta | {"tape_sha256":tape_pin}
        receipt_pin = custody.write_once(safe,receipt)
        registry["jobs"].append(job | {"execution_sha256":receipt_pin,"tape_sha256":tape_pin})
        receipts.append(receipt); safe_paths.append(safe); tape_paths.append(tape)
    return registry,expected,checkpoints,physics,receipts,safe_paths,tape_paths,scope,original,results,material,release


def replacement(raw, update):
    value = __import__("json").loads(raw,object_pairs_hook=custody.unique)
    update(value)
    return custody.encode(value)+b"\n"


def verify():
    with TemporaryDirectory() as dirname:
        (registry,expected,parents,physics,fixtures,safe_paths,tape_paths,scope,origin,results,material,release) = stored_fixture(Path(dirname))
        jobs = owner.authorize_registry(registry)
        jmap = {job["job_id"]:job["account"] for job in jobs}
        status = "\n".join(f"{number}|COMPLETED|0:0|{account}|hpg-rtx6000|cpu=2,gres/gpu=1"
                           for number,account in jmap.items())
        assert owner.admit_scheduler(status,jmap,"80322") == jmap
        fails(lambda: owner.admit_scheduler(status.replace("gres/gpu=1","gres/gpu=3",1),jmap,"80322"),"allocation")
        fails(lambda: owner.admit_scheduler(status.replace("COMPLETED","FAILED",1),jmap,"80322"),"allocation")
        fails(lambda: owner.authorize_registry(registry | {"jobs":jobs[::-1]}),"seed, route")
        receipts,tapes = owner.sealed_workers(results,jobs,expected,parents,physics)
        ordered,stock,edited,untouched,kl = owner.scalar_blocks(receipts,tapes)
        assert owner.verify_owner_source(scope,origin,material,registry["materialization_sha256"],release,ordered,receipts) == [2100,4163]
        report = score.grade(stock,edited,untouched,kl,[row[1] for row in ordered])
        for route in score.ROUTES:
            np.testing.assert_allclose([report["paired_primary_effects"][f"{route}.{name}"]["mean"] for name in score.METRICS],
                                       [.10,.02,.10,.12],atol=1e-12,rtol=0)
            assert report["decision"]["by_route"][route]["passes_registered_route_test"]
        assert ordered[0][0] not in repr(report) and "records" not in report
        assert report["decision"]["independent_confirmation_authorized"] is False

        altered = list(tapes)
        altered[2] = replacement(altered[2],lambda value: value["records"][0]["untouched"].__setitem__(1,-0.))
        fails(lambda: owner.scalar_blocks(receipts,altered),"untouched-LLM NLL words")
        altered[2] = replacement(tapes[2],lambda value: value["records"].reverse())
        fails(lambda: owner.scalar_blocks(receipts,altered),"opaque article order")
        altered[2] = tapes[2].replace(b'"articles":24',b'"articles":24,"articles":24',1)
        fails(lambda: owner.scalar_blocks(receipts,altered),"duplicate sealed JSON")
        changed = deepcopy(fixtures[0])
        changed["old_checkpoint_sha256"] = digest("unexpected historical fit")
        fails(lambda: owner.safe_worker(jobs[0],changed,expected,parents,physics),"old archive")
        changed = deepcopy(fixtures[0])
        changed["physical_replay"][owner.EDITS[0]]["frobenius"] += .001
        fails(lambda: owner.safe_worker(jobs[0],changed,expected,parents,physics),"physical dose")
        safe_paths[0].chmod(0o644)
        fails(lambda: owner.sealed_workers(results,jobs,expected,parents,physics),"owner-only")
        safe_paths[0].chmod(0o600)
        with tape_paths[5].open("ab") as output:
            output.write(b" ")
        fails(lambda: owner.sealed_workers(results,jobs,expected,parents,physics),"registered seal")


if __name__ == "__main__":
    verify()
    print("Invented six-job NQ scheduler, fit/physics seals, exact role and untouched NLL equality, and safe-only grade passed.")

"""Invented source, BF16 reader and separately committed output checks."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from kam_live_token_factorial import LiveTokenAdapter
import scoring_role as custody
import score_weight_dose as scorer


def fail(call, snippet):
    try:
        call()
    except ValueError as problem:
        assert snippet in str(problem), problem
    else:
        raise AssertionError("invalid fixture was accepted")


def opaque(message):
    return sha256(message.encode()).hexdigest()


def materialized(role):
    lineage = {key: opaque(f"{role}-{key}") for key in custody.LINEAGE}
    lineage.update(role=role, tokenizer_sha256=custody.TOKENIZER, tokenizer_config_sha256=custody.TOKENIZER_CONFIG)
    wire = {"study": custody.TOKENS, **lineage, "rows": []}
    ranges = {"study": custody.RANGES, **lineage, "rows": []}
    orientation = {"study": custody.ORIENTATION, **lineage, "rows": []}
    lengths = []
    for index in range(2*custody.ROLES[role]):
        band = index//custody.ROLES[role]
        width = 2070 + index if not band else 4110 + index
        identity = opaque(f"{role}-{index}")
        intact = [*custody.HEADER]+[3]*(width-len(custody.HEADER)-len(custody.TRAILER))+list(custody.TRAILER)
        intact[9:12], intact[16:19], intact[23:26] = [2,5,7], [8,3,4], [9,1,6]
        removed = intact[:9] + intact[23:26] + intact[12:]
        sham = intact[:16] + intact[23:26] + intact[19:]
        lookup = {"I": intact, "R": removed, "S": sham}
        order = ["R", "S", "I"] if index % 2 == 0 else ["S", "I", "R"]
        common = {"id": identity, "width_band": custody.BANDS[band], "prompt_width": width}
        target = [4, 7, 2][:1+index%3]
        wire["rows"].append({**common, "views": [lookup[view] for view in order]})
        ranges["rows"].append({**common, "receiver": width-6, "spans": [[9,12],[16,19],[23,26]]})
        orientation["rows"].append({**common, "view_roles": order, "span_roles": ["W","C","D"],
                                    "target": target, "target_sha256": custody.target_digest(target)})
        lengths.append(width+len(target)-1)
    ranges["wire_sha256"] = custody.file_digest(wire)
    orientation.update(wire_sha256=custody.file_digest(wire), ranges_sha256=custody.file_digest(ranges))
    material = {"study": custody.SOURCE, **lineage, "articles": len(lengths),
                "articles_by_width": dict.fromkeys(custody.BANDS, custody.ROLES[role]),
                "exact_source_case_and_geometry_replayed": len(lengths), "exact_native_donor_ranges_replayed": len(lengths),
                "max_native_input_length": max(lengths), "native_input_limit": 8192, "technical_violations": 0,
                "only_selected_role_pointer_file_opened": True, "all_opened_shard_ranks_inside_28_to_45": True,
                "source_labels_owner_only": True, "predecessor_source_or_membership_opened": False,
                "previous_basis_data_opened": False, "prior_outcomes_opened": False, "target_labels_in_worker_wire": False,
                "model_run": False, "scoring_authorized": False,
                "artifacts_sha256": dict(zip(custody.FILES, map(custody.file_digest,(wire,ranges,orientation)),strict=True))}
    return material, wire, ranges, orientation


def verify_role(role):
    material, wire, ranges, orientation = materialized(role)
    material_pin = custody.file_digest(material)
    packet = custody.prepare_packet(material, material_pin, wire, ranges, orientation)
    assert all(row.keys() == {"id", "target", "view_roles"} for row in packet["rows"])
    rows = custody.assemble_role(material, material_pin, wire, ranges, packet)
    assert len(rows) == 2*custody.ROLES[role] and Counter(row["width_band"] for row in rows) == material["articles_by_width"]
    mutation = deepcopy(packet)
    mutation["rows"][1]["id"] = mutation["rows"][0]["id"]
    fail(lambda: custody.assemble_role(material, material_pin, wire, ranges, mutation), "article order or identity")
    mutation = deepcopy(packet)
    mutation["rows"][0]["view_roles"] = ["I", "R", "S"]
    fail(lambda: custody.assemble_role(material, material_pin, wire, ranges, mutation), "registered range")
    wrong = deepcopy(orientation)
    wrong["rows"][0]["target"][0] += 1
    modified = deepcopy(material)
    modified["artifacts_sha256"][custody.FILES[2]] = custody.file_digest(wrong)
    fail(lambda: custody.prepare_packet(modified, custody.file_digest(modified), wire, ranges, wrong), "exact answer membership")
    release = {key: packet[key] for key in custody.PACKET_BINDINGS}
    release.update(study=custody.RELEASE, protocol_sha256=custody.PROTOCOL, physics_sha256=custody.PHYSICS,
                   scoring_authorized=True, target_packet_sha256=custody.file_digest(packet),
                   engineering_registry=None if role == "engineering" else {})
    custody.admit_release(release, role, material, material_pin)
    release["scoring_authorized"] = False
    fail(lambda: custody.admit_release(release, role, material, material_pin), "score release")
    return rows


def verify_phase_custody():
    physics = {"study": "kam-nq-evidence-specific-weight-geometry-v1", "job_id": "54273233",
               "physics_admitted": True, "private_issued_weight_sha256": custody.WEIGHT_TAPE,
               "selected_frobenius_radius": 0.05, "score_or_prompt_opened": False}
    material, wire, ranges, owner = materialized("engineering")
    material_pin = custody.file_digest(material)
    packet = custody.prepare_packet(material, material_pin, wire, ranges, owner)
    score_source_pin = opaque("fixture score stage")
    projection = {key: packet[key] for key in custody.PACKET_BINDINGS}
    projection.update(study=custody.PROJECTION, protocol_sha256=custody.PROTOCOL, physics_sha256=custody.PHYSICS,
                      owner_target_projection_authorized=True, worker_stage_sha256=score_source_pin, engineering_registry=None)
    assert custody.admit_projection(projection, "engineering", material, material_pin, physics, None) == material["artifacts_sha256"]
    fail(lambda: custody.admit_projection(projection, "engineering", material, material_pin, physics | {"physics_admitted":False}, None),
         "physical dose")
    eval_material, eval_wire, eval_ranges, eval_owner = materialized("evaluation")
    eval_pin = custody.file_digest(eval_material)
    eval_packet = custody.prepare_packet(eval_material, eval_pin, eval_wire, eval_ranges, eval_owner)
    evaluation = projection | {key: eval_packet[key] for key in custody.PACKET_BINDINGS}
    fail(lambda: custody.admit_projection(evaluation, "evaluation", eval_material, eval_pin, physics, None), "all six")

    jobs, scheduler = [], []
    technical = {"stock_parity_views": 24, "issued_weight_views": 144, "untouched_views": 0, "native_b1_count": 192,
                 "stock_up_output_and_vocab_exact": True, "frozen_model_and_routed_operands_exact": True,
                 "stock_vocab_words_aggregate_sha256": opaque("frozen registered words")}
    registry = {"engineering_materialization_sha256": material_pin, "engineering_target_packet_sha256": custody.file_digest(packet),
                "engineering_source_release_sha256": opaque("source release"), "jobs": jobs}
    shared = {"study": custody.ENGINEERING, "phase": "engineering", "articles": 8, "stage_sha256": score_source_pin,
              "protocol_sha256": custody.PROTOCOL, "physics_receipt_sha256": custody.PHYSICS,
              "weight_tape_sha256": custody.WEIGHT_TAPE, "native_precision": custody.NATIVE_PRECISION,
              "materialization_sha256": registry["engineering_materialization_sha256"],
              "target_packet_sha256": registry["engineering_target_packet_sha256"],
              "source_release_sha256": registry["engineering_source_release_sha256"],
              "archived_weight_selected_radius": 0.05, "owner_orientation_opened": False,
              "independent_holdout_opened": False, "individual_scores_exported": False, "scores_serialized": False,
              "technical": technical}
    with tempfile.TemporaryDirectory() as dirname:
        root = Path(dirname)
        for index, (seed, route) in enumerate(custody.SLOTS):
            job = {"seed":seed, "route":route, "job_id":str(774200+index), "account":"uf-dsi"}
            path = root/f"engineering-{seed}-{route}-{job['job_id']}"
            path.mkdir(mode=0o700)
            sha = custody.write_once(path/"execution.safe.json", shared | job)
            jobs.append(job | {"execution_sha256":sha})
            scheduler.append(f"{job['job_id']}|COMPLETED|0:0|uf-dsi|hpg-rtx6000|cpu=2,gres/gpu=1")
        evaluation["engineering_registry"] = registry
        with patch.object(custody.subprocess, "check_output", return_value="\n".join(scheduler)):
            assert custody.admit_projection(evaluation, "evaluation", eval_material, eval_pin, physics, root)
            assert len(custody.admit_engineering(registry, score_source_pin, root)) == 6
            fail(lambda: custody.admit_engineering(registry | {"jobs":jobs[:-1]}, score_source_pin, root), "all six")
        with patch.object(custody.subprocess, "check_output", return_value="\n".join(scheduler[:-1])):
            fail(lambda: custody.admit_engineering(registry, score_source_pin, root), "six-job")


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Identity()

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        assert attention_mask.dtype == torch.bool and bool(attention_mask.all()) and not use_cache and past_key_values is None
        assert position_ids.tolist() == [list(range(input_ids.shape[1]))]
        h = torch.stack(((input_ids % 5).float(), (input_ids % 3).float(),
                         (position_ids % 7).float(), torch.ones_like(input_ids).float()), -1).bfloat16()
        y = self.block(h)
        return SimpleNamespace(last_hidden_state=y, past_key_values=None)


class ToyReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ToyBackbone()
        self.lm_head = nn.Linear(4, 18, bias=False, dtype=torch.bfloat16)
        self.config = SimpleNamespace(vocab_size=18)


def miniprompts(rows):
    return [{**row, "views": {"I":[1,i%5,3,5,7,9], "R":[1,4,3,5,7,9], "S":[1,i%5,3,2,7,9]}}
            for i, row in enumerate(rows)]


def scoring():
    torch.manual_seed(90)
    model = ToyReader().eval().requires_grad_(False)
    # The real archived adapter class and exact commissioned B1 scoring entry point.
    archived = LiveTokenAdapter(4, "top4-silu", 19).eval().requires_grad_(False)
    with torch.no_grad():
        archived.up.weight.copy_(torch.arange(archived.up.weight.numel()).reshape_as(archived.up.weight)/2048)
        archived.query_out.weight.copy_(torch.randn_like(archived.query_out.weight) / 6)
        features = torch.ones(1, 2, archived.query_in.in_features)
        unmodified_branch = archived.query_in(features)
        for route in scorer.ROUTES:
            with scorer.freeze_route(archived, route, "cpu") as route_module:
                expected = unmodified_branch if route == "top4-silu" else unmodified_branch * 0.5
                assert torch.equal(route_module.query_in(features), expected)
                assert bool(route_module.sparse) and bool(route_module.silu) == (route == "top4-silu")
    stock = archived.up.weight.detach().bfloat16().contiguous()
    issued = {name: stock.clone() for name in scorer.EDITS}
    for index, name in enumerate(scorer.EDITS):
        issued[name][0, index] = (stock[0,index].double() + (-.05 if name.endswith("-minus") else .05)).bfloat16()
    norms = {name: {"frobenius": float((words.double()-stock.double()).norm()),
                    "changed_bf16_words": int((words.view(torch.int16) != stock.view(torch.int16)).sum())}
             for name,words in issued.items()}
    key = scorer.slot(731201,"top4-odd")
    physics = {"exact_attempt_diagnostics":{"0.05":{"passed_conditions":{key:{"target_frobenius":.05,"by_signed_ray":norms}}}},
               "six_conditions":{key:{"stock_weight_sha256":scorer.native_stage.tensor_fingerprint(stock)}}}
    assert len(scorer.bound_issued(physics, stock, issued, 731201, "top4-odd")) == 6
    altered = dict(issued)
    altered[scorer.EDITS[0]] = stock
    fail(lambda: scorer.bound_issued(physics,stock,altered,731201,"top4-odd"), "dose")
    read = scorer.archived_score.scoring_function(model, model.model.block, lambda: torch.autocast("cpu", dtype=torch.bfloat16))
    engineering = miniprompts(verify_role("engineering"))
    evaluation = miniprompts(verify_role("evaluation"))
    for route in scorer.ROUTES:
        with patch.object(scorer.archived_score, "mean_token_nll", side_effect=AssertionError("hidden engineering NLL tuning")):
            technical, records = scorer.evaluate("engineering", engineering, archived, issued, model, read, route, device="cpu")
        assert technical["stock_parity_views"] == 24 and technical["native_b1_count"] == 192 and records == []
        technique, records = scorer.evaluate("evaluation", evaluation, archived, issued, model, read, route, device="cpu")
        assert technique["stock_parity_views"] == 6 and technique["native_b1_count"] == 582 and len(records) == 24
        assert not model.model.block._forward_hooks
        for row in records:
            assert row.keys() == {"id", "width_band", "stock", "untouched", "edits"}
            assert set(row["edits"]) == set(scorer.EDITS)
            assert all(len(item["nll"]) == 3 and item["removed_kl"] >= 0 for item in row["edits"].values())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        engineer = root/"engineered"
        scorer.publish(engineer,{"generated":True},[])
        assert {path.name for path in engineer.iterdir()} == {"execution.safe.json"}
        evaluation_path = root/"evaluated"
        result_pin = scorer.publish(evaluation_path,{"generated":True},records)
        result = custody.read_json(evaluation_path/"execution.safe.json",result_pin)
        tape = custody.read_json(evaluation_path/"scores.private.json",result["tape_sha256"])
        assert tape["records"] == records and "records" not in result
        fail(lambda: scorer.publish(evaluation_path,{"generated":True},records), "fresh")
    stock_logits = torch.tensor([[0.,1.,2.],[0.,-700.,1000.]], dtype=torch.bfloat16)
    other_logits = torch.tensor([[2.,0.,-4.],[1100.,-350.,-1200.]], dtype=torch.bfloat16)
    observed = scorer.forward_kl(stock_logits, other_logits)
    target = F.log_softmax(stock_logits.double(),-1)
    student = F.log_softmax(other_logits.double(),-1)
    expected = float((target.exp()*(target-student)).sum(-1).mean())
    assert abs(observed-expected) < 1e-11 and scorer.forward_kl(stock_logits, stock_logits) == 0.
    assert scorer.forward_kl(other_logits,stock_logits) != observed


def main():
    torch.set_num_threads(1)
    verify_phase_custody()
    scoring()
    print("Invented two-route NQ role custody, archived B1 replay, 192/582 exact forward budgets, KL orientation and sealed output passed.")


if __name__ == "__main__":
    main()

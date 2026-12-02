"""Generated-only replay of E436 custody, author arithmetic and paired decisions."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from arithmetic_e436 import execute_completion, load_author, read_target
import custody_e436 as c
from e424_io import Stop, digest, encode, stable_json, write_new
import grade_e436 as stage
from reduction_e436 import ReportBootstrap, decide, grade

FIXTURE = c.Scope(cases=4, components=3, table=2, prose=2, max_context=7)
TOKEN = digest(b"synthetic only")


def utf8(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def rejects(call, reason):
    try:
        call()
    except Stop as e:
        assert str(e) == reason, str(e)
    else:
        raise AssertionError(f"expected {reason}")


def header(input_pin, output_pin, pred):
    return {"study": c.READER, "protocol_sha256": c.PROTOCOL, "stage_sha256": c.INFERENCE_STAGE,
            "qualification_sha256": c.QUALIFICATION, "input_sha256": input_pin, "predictions_sha256": output_pin,
            "views": FIXTURE.views, "batch_size": 16, "max_new_tokens": 96, "no_owner_key_opened": True,
            "runtime": {"torch": "2.8.0+cu128", "transformers": "generated-runtime",
                        "accelerator": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                        "cuda_runtime": "12.8", "device_bytes": 400, "dtype": "bfloat16", "tf32_allowed": False,
                        "backbone": "meta-llama/Meta-Llama-3-8B-Instruct", "revision": "uf-hpg-2024-04-19",
                        "backbone_receipt_sha256": TOKEN, "attention_backend": "sdpa"},
            "generation": {"batches_by_width": {"256": 1}, "stop_counts": dict(Counter(r["stop_reason"] for r in pred)),
                           "eos_token_ids": [128001, 128009], "do_sample": False, "model_load_s": 1.,
                           "timed_generation_wall_s": 2., "generated_tokens": sum(r["generated_tokens"] for r in pred),
                           "peak_allocated_bytes": 100, "peak_reserved_bytes": 200}}


def fake_source(input_pin, key_pin):
    common = {"study": c.E434_STUDY, "protocol_sha256": c.E434_PROTOCOL, "stage_sha256": c.E434_STAGE,
              "e429_source_sha256": c.E429_SOURCE, "author_code_sha256": c.AUTHOR_SHA,
              "tokenizer_sha256": c.TOKENIZER, "tokenizer_config_sha256": c.TOKENIZER_CONFIG,
              "qualification_aggregate_only": True, "predictions_or_model_opened": False,
              "cohort_admitted": True, "status": "qualified_fixed_arithmetic_capacity",
              "shared_official_test_source_sensitivity": True,
              "counts": {"selected_pairs_after_component_cap": FIXTURE.cases,
                         "max_pairs_per_conservative_component": 2,
                         "selected_conservative_e429_report_components": FIXTURE.components,
                         "selected_source_type_counts": {"table": FIXTURE.table, "text": FIXTURE.prose},
                         "selected_max_input_tokens": FIXTURE.max_context,
                         "tokens_changed_per_edited_view_by_case": {"1": FIXTURE.cases},
                         "main_pair_floor_at_least_80": True, "main_conservative_report_floor_at_least_45": True,
                         "original_e429_report_separation_gate_promoted": False}}
    base = dict(common, private_wires_written=False)
    packet = dict(common, private_wires_written=True,
                  private_file_sha256={c.INFERENCE_WIRE: input_pin, c.OWNER_WIRE: key_pin})
    assert c.qualify(base, packet, FIXTURE)[c.OWNER_WIRE] == key_pin
    return base, packet


def make_packets():
    read, keys, outputs = [], [], []
    for case in range(4):
        kind = "table" if case < 2 else "text"
        base_program = ["add", "12", "4"]
        edited_program = ["add", "17", "4"]
        for j, role in enumerate(c.ROLES):
            identity = digest(encode(["generated view", case, j]))
            tokens = [128000, 90, 100, 41, 50, 61, 72]
            edit = None
            if j:
                a, b, fresh = (("$12", "$17", 2) if j == 1 else ("€23", "€28", 3))
                tokens[fresh] += 1
                edit = {"prompt_character_offset": 51 + fresh, "prompt_utf8_byte_offset": 55 + fresh,
                        "token_span": [fresh, fresh+1], "visible_occurrence": [40, 43],
                        "within_payload_ndigit": 42, "old_lexeme": a, "new_lexeme": b,
                        "program_argument_index": 0 if j == 1 else None}
            key = {"id": identity, "paired_case": digest(encode(["pair", case])),
                   "opaque_report_component": digest(encode(["report", max(0,case-1)])),
                   "original_question_ordinal": case, "role": role, "display_slot": 2, "candidate_kind": kind,
                   "original_visible_candidate_ordinals": [17, 8, 3], "edit": edit,
                   "reference_program": edited_program if j == 1 else base_program,
                   "author_execution_five_decimal": {"numerator": 21 if j == 1 else 16, "denominator": 1},
                   "input_ids_commitment": digest(encode(tokens))}
            sample = edited_program if j == 1 and case != 1 else base_program
            if j == 0 and case == 3:
                sample = ["subtract", "20", "4"]
            if j == 2 and case == 2:
                sample = ["multiply", "8", "2"]
            completion = json.dumps([sample], ensure_ascii=False)
            count, stop = 10, "eos"
            if j == 0 and case == 2:
                completion = "  [] \n"  # count an explicit abstention, keeping the row in the denominator
            if j == 1 and case == 0:
                completion = '[["add","+17","4"]] '
                count, stop = 96, "length"
            if j == 0 and case == 3:
                # The actual Unicode completion wire must round-trip without ASCII escaping.
                completion = '[["add","−4","20"]]'
            keys.append(key)
            read.append({"id": identity, "input_ids": tokens})
            outputs.append({"id": identity, "completion": completion, "generated_tokens": count, "stop_reason": stop})
    return tuple(sorted(a, key=lambda v: v["id"]) for a in (read, keys, outputs))


def numbers(author):
    def pick(s, expected, name):
        got = execute_completion(author, s)
        assert got.status == name and got.author_value == expected
        return got
    got = pick('[["add","1,200","50%"]]', Fraction(2401,2), "binary_executed")
    assert got.exact_value == Fraction(2401, 2)
    got = pick('[["subtract","−12","const_m1"]]', Fraction(-11), "binary_executed")
    assert got.exact_value == Fraction(-11)
    pick('[["multiply","0.025","200"]]', Fraction(5), "binary_executed")
    pick('[["divide","2","3"]]', Fraction(66667,100000), "binary_executed")
    pick('[["divide","2","0"]]', None, "arithmetic_error")
    pick('[["greater","2","1"]]', None, "outside_registered_binary_arithmetic")
    pick('[["table_sum","row","none"]]', None, "outside_registered_binary_arithmetic")
    pick('[["add","3","4"],["add","#0","2"]]', None, "outside_registered_binary_arithmetic")
    pick("[]", None, "abstain")
    pick('[["divide","#0","2"]]', None, "invalid")
    rounded = execute_completion(author, '[["multiply","0.000005","const_1"]]')
    assert rounded.author_value == Fraction(1,100000) and rounded.exact_value == 0
    rejects(lambda: read_target({"numerator": 10, "denominator": 10}), "e436-reference-rational-canonicalization")


def gates():
    p = {"cases": 20, "numerator": 1, "paired_cluster95_pp": [0.001, 10.]}
    s = {"cases": 20, "paired_cluster_one_sided_lower95_pp": -4.999}
    assert decide(p,s)["passes"]
    assert not decide({**p, "numerator": 0},s)["passes"]
    assert not decide({**p, "paired_cluster95_pp": [0.,12.]},s)["passes"]
    assert not decide(p,{**s,"paired_cluster_one_sided_lower95_pp": -5.})["passes"]
    groups = ("G","G","Z","J")
    w = ReportBootstrap(groups, draws=300)
    signals = [1,-1,1,0]
    use = np.array([True,True,False,True])
    observed = w.describe(np.asarray(signals), use)
    raw = []
    for draw in w.sample:
        rows = [signals[i] for i, group in enumerate(w.groups) if use[i] for _ in range(draw[group])]
        if rows:
            raw.append(100*sum(rows)/len(rows))
    assert observed["finite_resamples"] == len(raw)
    assert np.allclose(observed["paired_cluster95_pp"], np.quantile(raw,[.025,.975]))


def fixture(root, author):
    inputs, keys, preds = make_packets()
    i_raw = b"".join(map(encode, inputs))
    k_raw = b"".join(map(encode, keys))
    p_raw = b"".join(map(utf8, preds))
    i_pin, k_pin, p_pin = map(digest, (i_raw, k_raw, p_raw))
    src, private = fake_source(i_pin, k_pin)
    head = header(i_pin, p_pin, preds)
    c.verify_header(head, c.INFERENCE_STAGE, i_pin, FIXTURE)
    blinded = c.load_inputs(i_raw, FIXTURE)
    predicted = c.load_predictions(p_raw, blinded, FIXTURE)
    c.verify_inference_counts(head, blinded, predicted)
    joined = c.owner_join(k_raw, blinded, predicted, author, FIXTURE)
    results = grade(author, joined, frozenset([0,2]), draws=300)
    whole = results["endpoint_results"]["all_registered_cases"]
    assert whole["operand_changed_minus_same_completion_stale"]["numerator"] == 2
    assert whole["original_author_correct"]["numerator"] == 3
    assert whole["sham_author_correct_original"]["numerator"] == 4
    assert whole["author_correct_triplet"]["numerator"] == 2
    assert whole["exact_reference_grounded_correct_triplet"]["numerator"] == 1
    assert whole["exact_reference_grounded_correct_switch"]["numerator"] == 1
    assert results["endpoint_results"]["conditional_on_correct_original"][
        "operand_changed_minus_same_completion_stale"]["cases"] == 3
    assert results["endpoint_results"]["prelocked_report_separated_sensitivity"][
        "operand_changed_minus_same_completion_stale"]["cases"] == 2
    bad = [r.copy() for r in preds]
    bad[0].update(stop_reason="length", generated_tokens=95)
    rejects(lambda: c.load_predictions(b"".join(map(utf8,bad)),blinded,FIXTURE),
            "e436-prediction-full-roster-or-rows")
    wrong = [r.copy() for r in keys]
    edited = next(r for r in wrong if r["role"] == "operand")
    edited["edit"] = {**edited["edit"], "new_lexeme": "719"}
    rejects(lambda: c.owner_join(b"".join(map(encode,wrong)),blinded,predicted,author,FIXTURE),
            "e436-owner-registered-digit-shift")
    wrong_inputs = [r.copy() for r in inputs]
    wrong_inputs[0]["id"] = wrong_inputs[1]["id"]
    rejects(lambda: c.load_inputs(b"".join(map(encode,wrong_inputs)),FIXTURE),
            "e436-blind-view-order-or-source-tokens")
    altered_receipt = {**head, "generation": {**head["generation"], "generated_tokens": 1}}
    rejects(lambda: c.verify_inference_counts(altered_receipt, blinded, predicted),
            "e436-original-inference-batch-stop-and-token-reconciliation")
    # Exercise real owner entry ordering: validation errors cannot call the owner key opener.
    io = root / "blind"
    io.mkdir(mode=0o700)
    args = SimpleNamespace(qualification_safe=io/"safe", packet_safe=io/"packet", inference_wire=io/"inputs",
                           prediction_safe=io/"header", predictions=io/"predicted", owner_key=io/"owner-key",
                           output=io/"output", grade_stage_sha256=TOKEN,
                           inference_stage_sha256=c.INFERENCE_STAGE, prediction_safe_sha256=TOKEN,
                           e429_source_safe=None,e429_exposure=None,
                           reader_job_id=None,grade_job_id=None,author_code=io/"unused-pinned-by-fixture")
    paths = {}
    for path, data in ((args.qualification_safe,encode(src)),(args.packet_safe,encode(private)),
                      (args.inference_wire,i_raw),(args.prediction_safe,encode(head)),
                      (args.predictions,p_raw),(args.owner_key,k_raw)):
        paths[path] = write_new(path,data)
    args.prediction_safe_sha256 = paths[args.prediction_safe]
    original_reader = stage.read_bytes
    accessed = []
    def trace(path, *a, **kw):
        accessed.append(path)
        return original_reader(path,*a,**kw)
    with patch.object(stage, "verify_stage"), patch.object(stage, "QUALIFICATION", paths[args.qualification_safe]), patch.object(
        stage, "PACKET", paths[args.packet_safe]
    ),patch.object(stage,"INPUT_PIN",i_pin),patch.object(stage,"KEY_PIN",k_pin), patch.object(
        stage,"qualify",side_effect=lambda a,b:c.qualify(a,b,FIXTURE)
    ),patch.object(stage,"verify_header",side_effect=lambda a,b,d:c.verify_header(a,b,d,FIXTURE)),patch.object(
        stage,"load_inputs",side_effect=lambda a:c.load_inputs(a,FIXTURE)
    ),patch.object(stage,"load_predictions",side_effect=lambda a,b:c.load_predictions(a,b,FIXTURE)),patch.object(
        stage,"read_bytes",side_effect=trace
    ), patch.object(stage, "NATIVE", FIXTURE), patch.object(stage, "load_author", return_value=author), patch.object(
        stage, "owner_join", side_effect=lambda a,b,d,e:c.owner_join(a,b,d,e,FIXTURE)
    ), patch.object(stage, "grade", side_effect=lambda a,b,d:grade(a,b,d,draws=300)):
        with args.predictions.open("ab") as out:
            out.write(b"x")
        rejects(lambda:stage.run(args),"artifact-hash-or-size")
        assert args.owner_key not in accessed
        args.predictions.write_bytes(p_raw)
        pin = stage.run(args)
        assert accessed[-1] == args.owner_key and digest(args.output.read_bytes()) == pin
        recorded = stable_json(args.output.read_bytes())
        assert recorded["owner_key_opened_after_all_authenticated_prediction_rows"]
        assert recorded["case_count"] == FIXTURE.cases and recorded["native_views"] == FIXTURE.views
        safe_cases = recorded["endpoint_results"]["all_registered_cases"]
        assert safe_cases["operand_changed_minus_same_completion_stale"]["numerator"] == 2

    clean = list(range(21)) + list(range(230, 318))
    sources = [36 + i % 237 for i in range(1147)]
    for i, n in enumerate(clean):
        sources[n] = i % 36
    role_safe = {"source_role": "official-test", "status": "official_test_source_qualified",
                 "artifacts": {"source-exposure-membership.private.json": c.E429_EXPOSURE},
                 "exposure_audit": {"official_primary_source_floor_pass": False}}
    role_doc = {"origin_component_by_test_ordinal": sources, "original_test_ordinals_for_primary": clean,
                "blind_wire_sha256": c.E429_WIRE}
    cases = [replace(joined[0], ordinal=i, component=digest(encode(sources[i]))) for i in range(230)]
    assert c.audit_report_separated(role_safe, role_doc, cases) == frozenset(range(21))
    cases[0] = replace(cases[0], component=cases[1].component)
    rejects(lambda:c.audit_report_separated(role_safe,role_doc,cases),
            "e436-opaque-and-original-report-component-bijection")
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--author-code", required=True, type=Path)
    settings = parser.parse_args()
    executor = load_author(settings.author_code)
    numbers(executor)
    gates()
    with TemporaryDirectory() as temp:
        result = fixture(Path(temp).resolve(), executor)
    print(encode({"study": "kam-e436-generated-owner-grade-qualification-v1", "generated_only": True,
                  "all_four_registered_author_operations": True, "honest_rational_rounding_disagreement": True,
                  "ascii_and_unicode_native_wire_roundtrip": True, "same_completion_counterfactual_pairing": True,
                  "commutative_reference_operands_and_triplet_scope_verified": True,
                  "conditional_and_source_type_denominators_verified": True,
                  "frozen_gate_boundaries_and_cluster_draws_verified": True,
                  "input_edit_stop_and_prediction_tamper_checks": True, "owner_key_stayed_sealed_on_blind_failure": True,
                  "selected_subset_opacity_bijection_negative": True, "full_cli_style_generated_join": True,
                  "generated_triplets": result["case_count"], "native_data_opened": False}).decode(), end="")

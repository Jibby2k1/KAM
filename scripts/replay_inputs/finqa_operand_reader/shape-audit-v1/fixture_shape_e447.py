"""Hand-checked shape cases and a complete generated score-seal replay."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import shape_e447 as e


def check_shapes():
    valid = '[["add","1","2"]]'
    table = '[["table_sum","row [] with \\"adjacent\\"","none"]]'
    assert e.shape(valid)["whole_original_single_four_op_binary_syntax"]
    assert e.shape(table)["whole_original_program"]
    assert not e.shape(table)["whole_original_single_four_op_binary_syntax"]
    assert e.shape(table)["has_outer_balanced_array"]
    assert not e.shape(table)["multiple_outer_balanced_arrays"]
    assert e.shape("[]")["whole_original_abstain"]
    assert e.shape(" \n")["empty_or_whitespace"]
    assert e.shape('{"plan":[]}')["has_strict_json_candidate_object"]
    assert not e.shape('{"plan":[]}')["has_outer_balanced_array"]
    assert e.shape('{"x":1,"x":2}')["has_outer_balanced_object"]
    assert not e.shape('{"x":1,"x":2}')["whole_strict_json"]
    assert not e.shape("[1e309]")["whole_strict_json"]
    assert e.shape(r'["\ud800"]')["whole_strict_json"]
    assert not e.shape("\u00a0[]")["whole_strict_json"]
    assert e.shape("[1,2}")["mismatched_delimiter"]
    assert e.shape('[[{"unfinished"')["unterminated_outer_array"]
    assert e.shape("{key:[not_json]}")["has_outer_balanced_object"]
    assert not e.shape("{key:[not_json]}")["has_strict_json_candidate_object"]
    fence = "```json\n" + valid + "\n```"
    assert e.shape(fence)["starts_json_fence"] and e.shape(fence)["contains_line_fence"]
    assert e.shape(fence)["first_valid_array_has_single_four_op_binary_syntax"]
    assert not e.shape(fence)["whole_original_program"]
    suffix = valid + "\n" + valid + " extra"
    findings = e.shape(suffix)
    assert findings["duplicate_strict_json_candidate_arrays"] and findings["multiple_strict_json_candidate_arrays"]
    assert findings["first_valid_array_has_nonwhitespace_suffix"] and not findings["whole_strict_json"]
    assert e.shape("echo twice. echo twice. echo twice.")["three_adjacent_repeated_lexical_blocks"]
    assert not e.shape("echo once. and then done.")["three_adjacent_repeated_lexical_blocks"]
    return ["", valid, fence, suffix, table, '{"answer":6}', '[["divide","2","0"]', "word word word", "[]"]


def file(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return e.digest(data)


def try_bad(args, protocol, header, directory, source_pin, raw_pin, count, reason, *, replace=None):
    if replace:
        header = {**header, **replace}
    bad = file(directory / "bad.json", e.canonical(header))
    args.prediction_receipt = directory / "bad.json"
    args.prediction_receipt_sha256 = bad
    try:
        e.analyze(args, protocol, count=count, max_prompt=17, source_input=source_pin,
                  parent_receipt=bad, parent_predictions=raw_pin)
    except ValueError as error:
        assert str(error) == reason
    else:
        raise AssertionError("generated bad release was accepted")


def check_wire(directory, texts):
    count = len(texts)
    opaque = [str(i).zfill(64) for i in range(count)]
    prompts = [{"id": i, "input_ids": [128000] + [1234] * 16} for i in opaque]
    source = directory / "reader.jsonl"
    source_pin = file(source, b"".join(map(e.canonical, prompts)))
    rows = [{"id": i, "completion": text, "generated_tokens": 96 if j in (3, 6, 7) else j+1,
             "stop_reason": "length" if j in (3, 6, 7) else "eos"} for j,(i,text) in enumerate(zip(opaque,texts))]
    p = directory / "predictions.private.jsonl"
    raw_pin = file(p, b"".join(map(e.canonical, rows)))
    generation = {"batches_by_width": {"256": 1}, "stop_counts": dict(Counter(r["stop_reason"] for r in rows)),
                  "eos_token_ids": [128001, 128009], "do_sample": False, "model_load_s": 1.0,
                  "timed_generation_wall_s": 2.0, "generated_tokens": sum(r["generated_tokens"] for r in rows),
                  "peak_allocated_bytes": 50, "peak_reserved_bytes": 100}
    header = {"study": e.PARENT_STUDY, "protocol_sha256": e.PARENT_PROTOCOL, "stage_sha256": e.PARENT_STAGE,
              "qualification_sha256": e.PARENT_QUALIFICATION, "input_sha256": source_pin, "predictions_sha256": raw_pin,
              "views": count, "batch_size": 16, "max_new_tokens": 96, "no_owner_key_opened": True,
              "runtime": {"torch": "2.8.0+cu128", "transformers": "fixture", "accelerator":
                          "NVIDIA RTX PRO 6000 Blackwell Server Edition", "cuda_runtime": "12.8", "device_bytes": 200,
                          "dtype": "bfloat16", "tf32_allowed": False, "backbone": "meta-llama/Meta-Llama-3-8B-Instruct",
                          "revision": "uf-hpg-2024-04-19", "backbone_receipt_sha256": "c"*64,
                          "attention_backend": "sdpa"}, "generation": generation}
    receipt = directory / "good.json"
    receipt_pin = file(receipt, e.canonical(header))
    args = SimpleNamespace(stage_sha256="a"*64, predictions=p, prediction_receipt=receipt,
                           prediction_receipt_sha256=receipt_pin, blind_input=source)
    good = e.analyze(args, "b"*64, count=count, max_prompt=17, source_input=source_pin,
                     parent_receipt=receipt_pin, parent_predictions=raw_pin)
    totals = good["shape_counts_by_stop_reason"]
    assert good["views"] == 9 and good["at_token_cap"] == 3 and good["stop_counts"] == {"eos": 6, "length": 3}
    assert totals["all"]["whole_original_program"] == 2 and totals["all"]["whole_original_abstain"] == 1
    assert totals["all"]["first_valid_array_has_single_four_op_binary_syntax"] == 3
    assert totals["length"]["multiple_strict_json_candidate_arrays"] == 1 and totals["eos"]["whole_object_json"] == 1
    raw = e.canonical(good).decode()
    assert all(text not in raw for text in texts if len(text) > 2)
    assert not good["arithmetic_or_answer_graded"] and not good["owner_key_opened"]
    out = directory / "summary.safe.json"
    assert e.output(out, good) == e.digest(out.read_bytes()) and out.stat().st_mode & 0o777 == 0o600
    try_bad(args, "b"*64, header, directory, source_pin, raw_pin, count,
            "e447-reconciled-original-batches-stops-and-generated-tokens",
            replace={"generation": {**generation, "generated_tokens": 12}})
    swapped = [rows[1], rows[0], *rows[2:]]
    new_raw = file(p, b"".join(map(e.canonical, swapped)))
    try_bad(args, "b"*64, header, directory, source_pin, new_raw, count,
            "e447-exact-prediction-row-and-order", replace={"predictions_sha256": new_raw})
    return {"generated_only": True, "passed": True, "hand_checked_shape_families": 19, "generated_wire_rows": count,
            "sealed_role_oblivious_joint_ingress": True, "trailing_and_fenced_candidates_are_diagnostics_only": True,
            "escaped_brackets_duplicate_keys_and_nonfinite_cases_checked": True,
            "resealed_wrong_order_rejected": True, "resealed_wrong_stop_or_token_receipt_rejected": True,
            "owner_output_count_only": True}


if __name__ == "__main__":
    texts = check_shapes()
    with TemporaryDirectory() as path:
        print(e.canonical(check_wire(Path(path).resolve(), texts)).decode(), end="")

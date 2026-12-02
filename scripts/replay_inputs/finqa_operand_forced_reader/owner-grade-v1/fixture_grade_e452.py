"""Generated matched grade with frozen E447 support and an E452-only greedy response restriction."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from e424_io import digest,read_bytes,write_new
import fixture_grade_e447 as prior_fixture
import grade_e452 as e
import shape_e447 as safe


def fixture(root,tokenizer,config,author):
    args,kwargs,baseline,rows=prior_fixture.declare(root,tokenizer,config,author)
    roles={r["id"]:(r["original_question_ordinal"],r["role"])
           for r in map(json.loads,args.owner_key.read_bytes().splitlines())}
    args.baseline_receipt=args.prediction_safe
    args.baseline_receipt_sha256=args.prediction_safe_sha256
    args.baseline_predictions=args.predictions
    args.forced_receipt=root/"forced.safe.json"
    args.forced_predictions=root/"forced.private.jsonl"
    options={**kwargs,"baseline_receipt":args.baseline_receipt_sha256,
             "baseline_predictions":baseline["predictions_sha256"],"preflight":args.preflight_sha256,
             "model":args.model_receipt_sha256}
    forced=[]
    for row in rows:
        text=row["completion"]
        if text=="[]":
            text='[["add","const_10","const_2"]]'
        if roles[row["id"]]==(3,"operand"):
            text='[["add","17","4"]]'
        forced.append({**row,"completion":text,"generated_tokens":len(text)+1})
    def reseal(data):
        args.forced_predictions.unlink(missing_ok=True)
        args.forced_receipt.unlink(missing_ok=True)
        p=write_new(args.forced_predictions,b"".join(map(safe.canonical,data)))
        header={**baseline,"study":e.method.STUDY,"inference_method":e.method.METHOD,
                "protocol_sha256":e.PROTOCOL,"stage_sha256":e.STAGE,
                "parent_e447_inference_stage_sha256":e.method.E447_STAGE,
                "parent_e447_inference_protocol_sha256":e.method.E447_PROTOCOL,
                "generation":{**baseline["generation"],"generated_tokens":sum(r["generated_tokens"] for r in data)},
                "predictions_sha256":p}
        args.forced_receipt_sha256=write_new(args.forced_receipt,safe.canonical(header))
    reseal(forced)
    calls=[]
    c=safe.read
    def observer(path,*rest,**flags):
        calls.append(path.name)
        return c(path,*rest,**flags)
    def observed_key(path,*rest,**flags):
        assert path==args.owner_key and {"predictions.jsonl","forced.private.jsonl","preflight.json"}<=set(calls)
        calls.append(path.name)
        return read_bytes(path,*rest,**flags)
    with patch.object(e,"check_stage"),patch.object(safe,"read",observer),patch.object(e,"read_bytes",observed_key):
        assert e.owner(args,**options)==digest(args.output.read_bytes())
        report=json.loads(args.output.read_bytes())
        old=report["baseline_e447_grade"]["endpoint_results"]["all_registered_cases"]
        cur=report["forced_e452_grade"]["endpoint_results"]["all_registered_cases"]
        match=report["forced_minus_e447_matched_pp"]["all_registered_cases"]
        change="operand_changed_minus_same_completion_stale"
        strict="exact_reference_grounded_correct_triplet"
        assert old[change]["numerator"]==1 and cur[change]["numerator"]==3
        assert match[change]["numerator"]==2 and match[change]["point_pp"]==50.
        assert match[strict]["numerator"]==1
        assert old[change]["cases"]==cur[change]["cases"]==match[change]["cases"]==4
        assert report["owner_key_opened_after_both_blind_streams_authenticated"]
        assert all(r["id"] not in args.output.read_text() for r in forced)
        forced[0]["completion"]="[]"
        forced[0]["generated_tokens"]=3
        reseal(forced)
        calls.clear()
        args.output=root/"invalid.empty.json"
        prior_fixture.require_error(lambda:e.owner(args,**options),
              "e452-empty-or-outside-unchanged-nonempty-grammar-or-bpe-count")
        assert "owner.jsonl" not in calls and not args.output.exists()
    return {"generated_only":True,"full_paired_custody_and_owner_targets":True,
            "cross_method_paired_changed_minus_stale_and_grounded_triplet":True,
            "no_empty_path_even_after_rehash_and_receipt_replay":True,
            "both_blind_streams_checked_before_key":True,"same_full_denominator":True,"passed":True}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for f in ("tokenizer-file","tokenizer-config","author-code"):
        cli.add_argument("--"+f,type=Path,required=True)
    args=cli.parse_args()
    with TemporaryDirectory() as tmp:
        finished=fixture(Path(tmp).resolve(),args.tokenizer_file,args.tokenizer_config,args.author_code)
    print(safe.canonical(finished).decode(),end="")

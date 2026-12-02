"""Authenticate both blind readers and compare the matched E452/E447 methods owner-locally."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import force_e452 as method
import grade_e447 as inherited
from e424_io import Stop, encode, need, pin, read_bytes, stage_lock, write_new
from reduction_e436 import ReportBootstrap, grade, row_outcomes
import shape_e447 as safe


STUDY = "kam-finqa-forced-single-arithmetic-owner-grade-e452-v1"
STAGE = "65a3bf283a2c74afad5b586b7ee688ce7f9a6001b183f2e1a5e7fcb00d617a4f"
PROTOCOL = "87d06c666784046e418a19bb82f62c89a92142938d28af845d927462724bb8cd"
E447_GRADE_STAGE = "bd9e18921af5d8f7efb34bc56ec2e82898e9f9e5d1131af54a596ed744ef633b"
PARENT_FILES = {"grade_e447.py","fixture_grade_e447.py","grammar_e447.py","shape_e447.py","grade_e436.py",
                "arithmetic_e436.py","custody_e436.py","e424_io.py","reduction_e436.py","program_readout.py",
                "fixture_e436.py"}
FILES = PARENT_FILES | {"PROSPECTIVE_E452.md","force_e452.py","E447_OWNER_GRADE.sha256","grade_e452.py",
                        "fixture_grade_e452.py","GENERATED_GRADE_E452.safe.json","HANDOFF_GRADE_E452.md"}
ROOT = Path(__file__).resolve().parent
MANIFEST = "E452_OWNER_GRADE.sha256"
HEADER_EXT = {"inference_method","parent_e447_inference_stage_sha256","parent_e447_inference_protocol_sha256"}
COMPARE = ("original_author_correct","operand_author_correct_changed","operand_author_correct_stale",
           "operand_changed_minus_same_completion_stale","sham_author_correct_original","sham_minus_original_author_accuracy",
           "author_correct_triplet","exact_reference_grounded_correct_switch","exact_reference_grounded_correct_triplet")
parent = inherited.parent
grammar = inherited.grammar
arithmetic = inherited.arithmetic


def check_stage(expected):
    rows = stage_lock(ROOT,MANIFEST,expected,FILES)
    need(rows["PROSPECTIVE_E452.md"] == PROTOCOL and rows["E447_OWNER_GRADE.sha256"] == E447_GRADE_STAGE
         and rows["force_e452.py"] == "1f0428466d364d86e04f54ba0c92b26d861ca4e9f4bcf4d371194b4f56512481",
         "e452-owner-stage-and-protocol-pins")
    pinned = dict((b,a) for a,b in (line.split(maxsplit=1) for line in
                  (ROOT/"E447_OWNER_GRADE.sha256").read_text().splitlines()))
    need(all(rows[x] == pinned[x] for x in PARENT_FILES),"e452-owner-unchanged-e447-numeric-stage")


def forced_header(header, model_pin, preflight_pin, input_pin, views):
    need(set(header) == inherited.HEADER | HEADER_EXT and header["study"] == method.STUDY
         and header["inference_method"] == method.METHOD and header["protocol_sha256"] == PROTOCOL
         and header["stage_sha256"] == STAGE and header["parent_e447_inference_stage_sha256"] == method.E447_STAGE
         and header["parent_e447_inference_protocol_sha256"] == method.E447_PROTOCOL,"e452-exact-forced-reader-identity")
    parent_shape = {field:header[field] for field in inherited.HEADER}
    parent_shape.update(study=grammar.STUDY,protocol_sha256=method.E447_PROTOCOL,stage_sha256=method.E447_STAGE)
    inherited.audit_header(parent_shape,model_pin,preflight_pin,input_pin,views)


def both_blind(args, *, scope=parent.NATIVE, input_pin=parent.INPUT_PIN, key_pin=parent.KEY_PIN,
               qualification_pin=parent.QUALIFICATION,packet_pin=parent.PACKET,
               baseline_receipt=method.E447_RECEIPT,baseline_predictions=method.E447_PREDICTIONS,
               preflight=method.E447_PREFLIGHT,model=method.MODEL_RECEIPT):
    need(args.baseline_receipt_sha256 == baseline_receipt and args.preflight_sha256 == preflight
         and args.model_receipt_sha256 == model,"e452-exact-baseline-preflight-and-model-pins")
    old_args = SimpleNamespace(**vars(args))
    old_args.inference_stage_sha256 = method.E447_STAGE
    old_args.prediction_safe = args.baseline_receipt
    old_args.prediction_safe_sha256 = baseline_receipt
    old_args.predictions = args.baseline_predictions
    older, entries, baseline = inherited.blind_ingress(old_args,scope=scope,input_pin=input_pin,key_pin=key_pin,
                                                         qualification_pin=qualification_pin,packet_pin=packet_pin)
    need(older["predictions_sha256"] == baseline_predictions,"e452-exact-e447-baseline-predictions-pin")
    header = inherited.stable_document(safe.read(args.forced_receipt,args.forced_receipt_sha256,64_000))
    forced_header(header,model,preflight,input_pin,scope.views)
    need(header["runtime"] == older["runtime"] and
         header["generation"]["batches_by_width"] == older["generation"]["batches_by_width"]
         and header["predictions_sha256"] != older["predictions_sha256"],"e452-matched-physical-runtime-and-batches")
    vocab = grammar.Vocabulary(args.tokenizer_file,args.tokenizer_config)
    dp = inherited.TokenLengths(vocab)
    predictions = {}
    raw = safe.read(args.forced_predictions,header["predictions_sha256"],8*1024**2)
    for ident,row in zip(entries,safe.wire(raw,scope.views),strict=True):
        need(set(row)==parent.PREDICTION_FIELDS and row["id"]==ident and row["stop_reason"]=="eos"
             and type(row["generated_tokens"]) is int and 2<=row["generated_tokens"]<=grammar.CAP,
             "e452-exact-forced-row-roster")
        text = row["completion"]
        nonempty=inherited.byte_program(text,method.force(entries[ident].grammar))
        need(nonempty is not None and dp.exact_count(nonempty,row["generated_tokens"]),
             "e452-empty-or-outside-unchanged-nonempty-grammar-or-bpe-count")
        predictions[ident]=row
    need(header["generation"]["generated_tokens"]==sum(r["generated_tokens"] for r in predictions.values()),
         "e452-exact-forced-generated-tokens")
    return older,header,entries,baseline,predictions


def matched(author, cases, baselines, separated=None, *, draws=20_000):
    need(len(cases)==len(baselines) and all((f.ordinal,f.component,f.kind,f.references,f.targets)==
         (b.ordinal,b.component,b.kind,b.references,b.targets) for f,b in zip(cases,baselines,strict=True)),
         "e452-matched-complete-original-owner-cases")
    fixed=[row_outcomes(author,c)[0] for c in cases]
    old=[row_outcomes(author,c)[0] for c in baselines]
    boot=ReportBootstrap([c.component for c in cases],draws=draws)
    subsets={"all_registered_cases":np.ones(len(cases),dtype=bool),"table":np.asarray([c.kind=="table" for c in cases]),
             "prose":np.asarray([c.kind=="text" for c in cases])}
    if separated is not None:
        subsets["prelocked_report_separated_sensitivity"]=np.asarray([c.ordinal in separated for c in cases])
    delta={k:np.asarray([int(f[k])-int(b[k]) for f,b in zip(fixed,old,strict=True)],dtype=np.int64) for k in COMPARE}
    return {name:{k:boot.describe(arr,mask) for k,arr in delta.items()} for name,mask in subsets.items()}


def owner(args, *, draws=20_000,**options):
    check_stage(args.grade_stage_sha256)
    need(args.output.is_absolute() and args.output.parent == args.output.parent.resolve()
         and not args.output.exists() and not args.output.is_symlink(),"e452-fresh-owner-output")
    need((args.e429_source_safe is None)==(args.e429_exposure is None),"e452-source-separated-paired-artifacts")
    old_hdr,header,entries,old,new=both_blind(args,**options)
    scope=options.get("scope",parent.NATIVE)
    author=arithmetic.load_author(args.author_code)
    # Both scores and the original preflight have been fully checked without opening targets.
    key=read_bytes(args.owner_key,options.get("key_pin",parent.KEY_PIN),8*1024**2)
    inputs={ident:entry.input_ids for ident,entry in entries.items()}
    baseline=parent.owner_join(key,inputs,old,author,scope)
    cases=parent.owner_join(key,inputs,new,author,scope)
    sensitivity=None
    if args.e429_source_safe is not None:
        source=parent.doc(args.e429_source_safe,parent.E429_SOURCE)
        exposure=parent.doc(args.e429_exposure,parent.E429_EXPOSURE,1024*1024,private=True)
        sensitivity=parent.audit_report_separated(source,exposure,cases)
    previous=grade(author,baseline,sensitivity,draws=draws)
    current=grade(author,cases,sensitivity,draws=draws)
    need(previous["case_count"]==current["case_count"]==scope.cases and
         previous["component_count"]==current["component_count"]==scope.components,"e452-exact-full-fixed-cohort")
    need(all(n.get("abstain",0)==0 for n in current["response_grammar_and_execution_counts"].values()),
         "e452-forced-method-no-abstentions")
    comparison=matched(author,cases,baseline,sensitivity,draws=draws)
    return write_new(args.output,encode({"study":STUDY,"inference_method":method.METHOD,"protocol_sha256":PROTOCOL,
                     "grade_stage_sha256":args.grade_stage_sha256,"inference_stage_sha256":STAGE,
                     "e447_parent_stage_sha256":method.E447_STAGE,"e447_preflight_sha256":args.preflight_sha256,
                     "e447_prediction_receipt_sha256":args.baseline_receipt_sha256,
                     "e447_predictions_sha256":old_hdr["predictions_sha256"],
                     "e452_prediction_receipt_sha256":args.forced_receipt_sha256,
                     "e452_predictions_sha256":header["predictions_sha256"],"e434_input_sha256":old_hdr["original_blind_input_sha256"],
                     "author_executor_sha256":arithmetic.AUTHOR_SHA,"aggregate_only":True,
                     "owner_key_opened_after_both_blind_streams_authenticated":True,"previous_decisions_changed":False,
                     "scope":"post hoc diagnostic on the same complete E434 publisher-test cohort",
                     "inference_slurm_job":inherited.checked_job(args.reader_job_id),"baseline_e447_grade":previous,
                     "forced_e452_grade":current,"forced_minus_e447_matched_pp":comparison,
                     "unchanged_nonempty_lexical_reachability":inherited.reachability(cases,entries,author),
                     "runtime":header["runtime"],"forced_generation":header["generation"]}))


def main():
    cli=ArgumentParser(description=__doc__)
    for f in ("qualification-safe","packet-safe","blind-input","owner-key","tokenizer-file","tokenizer-config",
              "author-code","preflight-safe","baseline-receipt","baseline-predictions","forced-receipt",
              "forced-predictions","output"):
        cli.add_argument("--"+f,type=Path,required=True)
    for f in ("grade-stage-sha256","model-receipt-sha256","preflight-sha256","baseline-receipt-sha256","forced-receipt-sha256"):
        cli.add_argument("--"+f,required=True)
    for f in ("e429-source-safe","e429-exposure"):
        cli.add_argument("--"+f,type=Path)
    cli.add_argument("--reader-job-id")
    try:
        print(owner(cli.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,OverflowError):
        raise SystemExit("e452-owner-custody-or-computation") from None


if __name__=="__main__":
    main()

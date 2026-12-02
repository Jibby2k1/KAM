"""Authenticate the distinct E447 decode and grade the original E434 triplets owner-locally."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import math
from pathlib import Path

import arithmetic_e436 as arithmetic
import custody_e436 as parent
from e424_io import Stop, encode, need, pin, read_bytes, stage_lock, write_new
from grade_e436 import checked_job
import grammar_e447 as grammar
from reduction_e436 import grade
import shape_e447 as safe


STUDY = "kam-finqa-finite-arithmetic-owner-grade-e447-v1"
METHOD = "greedy_finite_visible_numeric_menu_single_step_constrained_decoding"
ROOT = Path(__file__).resolve().parent
MANIFEST = "E447_OWNER_GRADE.sha256"
INFERENCE_STAGE = "4bb84fe69cd8cc3e0b5597bccff32287159ad37cdfb4f7e6599f05f9ff9f2990"
INFERENCE_PROTOCOL = "3752c128c6146cb5d13fc6a82269792b0ec1fee1a630e4e7b3c2b97a2ec8bd0b"
FILES = {"PROSPECTIVE_GRAMMAR_E447.md", "PROSPECTIVE_OWNER_GRADE_E447.md", "GRADE_HANDOFF_E447.md",
         "GENERATED_GRADE_E447.safe.json", "grade_e447.py", "fixture_grade_e447.py", "program_readout.py",
         "e424_io.py", "arithmetic_e436.py", "custody_e436.py", "reduction_e436.py", "grade_e436.py",
         "fixture_e436.py", "grammar_e447.py", "shape_e447.py"}
PINS = {
    "PROSPECTIVE_GRAMMAR_E447.md": INFERENCE_PROTOCOL,
    "e424_io.py": "d0980aa7f0aa9f14e6f0cb96f4454979ca39e0967afc56f3112dd078f6569841",
    "program_readout.py": safe.PARENT_PARSER_PIN,
    "arithmetic_e436.py": "917d292f2e83ecc07bd6b013e8d8e609a4ba34d8543120547611e6b8a7bfb2f6",
    "custody_e436.py": "8f9a795ab88b2cd4904bf2629873e1ac9c49829e4fec6be490b47e8c44def282",
    "reduction_e436.py": "7532f94ae925f40d2d24571aa1a2ea549d833b6fd7953adf4668c81e73a7cc25",
    "grade_e436.py": "b65d1a20e9019f5c7bc459fd2049354b4229a11acc1e06a475a0c3e356f58062",
    "fixture_e436.py": "9b0f90fb6a5faea9223487ea32acd6732e1e7274321a6114394ad7e8077f5047",
    "grammar_e447.py": "1b0e44047119d290bc961f61b3dade01c17c56de67561e2b5b60720ef4c6186f",
    "shape_e447.py": "1a3cb7f245ec008e73fd8e5e603d3d7a1590e8ae044f75f0de66fd32fde61f4b",
}
HEADER = {"study", "protocol_sha256", "stage_sha256", "preflight_sha256", "original_blind_input_sha256",
          "reader_parent_stage_sha256", "model_receipt_sha256", "predictions_sha256", "views", "batch_size",
          "no_owner_key_opened", "complete_finite_grammar_replay_passed", "max_new_tokens", "runtime", "generation"}
RUNTIME = {"torch", "transformers", "gpu", "dtype", "tf32", "attention", "cuda"}
GENERATION = {"batches_by_width", "stop_counts", "selected_eos", "model_load_s", "timed_wall_s",
              "peak_allocated_bytes", "peak_reserved_bytes", "generated_tokens"}
REACH = ("exact_authored_literals_representable", "exact_numeric_values_representable",
         "exact_numeric_values_representable_from_visible_operands_only",
         "author_and_rational_target_representable", "all_three_views_in_triplet")
FLAGS = REACH[:-1]


def verified_stage(expected):
    roster = stage_lock(ROOT, MANIFEST, expected, FILES)
    need(all(roster[k] == value for k,value in PINS.items()), "e447-grade-inherited-source-pins")
    return roster["PROSPECTIVE_OWNER_GRADE_E447.md"]


def stable_document(raw):
    doc = safe.DECODER.decode(raw.decode("utf-8"))
    need(type(doc) is dict and safe.canonical(doc) == raw, "e447-grade-canonical-receipt")
    return doc


def audit_header(header, model_pin, preflight_pin, input_pin, count):
    expected = {"study": grammar.STUDY, "protocol_sha256": INFERENCE_PROTOCOL, "stage_sha256": INFERENCE_STAGE,
                "preflight_sha256": preflight_pin, "original_blind_input_sha256": input_pin,
                "reader_parent_stage_sha256": safe.PARENT_STAGE, "model_receipt_sha256": model_pin,
                "views": count, "batch_size": safe.BATCH, "no_owner_key_opened": True,
                "complete_finite_grammar_replay_passed": True, "max_new_tokens": grammar.CAP}
    need(set(header) == HEADER and pin(header["predictions_sha256"]) and pin(model_pin)
         and all(type(header[k]) is type(v) and header[k] == v for k,v in expected.items()),
         "e447-grade-exact-constraint-receipt")
    runtime = header["runtime"]
    runtime_fixed = {"torch":"2.8.0+cu128", "gpu":"NVIDIA RTX PRO 6000 Blackwell Server Edition",
                     "dtype":"bfloat16", "tf32": False, "attention":"sdpa", "cuda":"12.8"}
    need(type(runtime) is dict and set(runtime) == RUNTIME and all(type(runtime[k]) is type(v) and runtime[k] == v
                                                                  for k,v in runtime_fixed.items())
         and type(runtime["transformers"]) is str and bool(runtime["transformers"]), "e447-grade-physical-runtime")
    gen = header["generation"]
    need(type(gen) is dict and set(gen) == GENERATION and gen["selected_eos"] == grammar.EOS
         and gen["stop_counts"] == {"eos": count}
         and all(type(gen[k]) in (float,int) and math.isfinite(gen[k]) and gen[k]>0
                 for k in ("model_load_s","timed_wall_s"))
         and all(type(gen[k]) is int and gen[k]>0
                 for k in ("peak_allocated_bytes","peak_reserved_bytes","generated_tokens"))
         and gen["peak_allocated_bytes"] <= gen["peak_reserved_bytes"], "e447-grade-exact-generation-envelope")


def byte_program(text, language):
    if type(text) is not str or not (2 <= len(text) < grammar.CAP) or not text.isascii():
        return None
    raw = text.encode("ascii")
    at = grammar.START
    for char in raw:
        at = language.next_byte(at,char)
        if at is None:
            return None
    return raw if at == grammar.END else None


class TokenLengths:
    """Independent byte-DP checking realizable counts, plus a final forced EOS."""
    def __init__(self,vocab):
        self.words = frozenset(vocab.tokens.pieces.values())
        self.maximum = max(map(len,self.words))

    def mask(self, raw):
        lengths = [1] + [0] * len(raw)
        for begin, count in enumerate(lengths):
            if count:
                for end in range(begin+1,min(len(raw),begin+self.maximum)+1):
                    if raw[begin:end] in self.words:
                        lengths[end] |= count << 1
        return lengths[-1] << 1

    def exact_count(self, raw, length):
        return bool(self.mask(raw) & (1 << length))


def blind_ingress(args, *, scope=parent.NATIVE, input_pin=parent.INPUT_PIN, key_pin=parent.KEY_PIN,
                  qualification_pin=parent.QUALIFICATION, packet_pin=parent.PACKET):
    base = parent.doc(args.qualification_safe, qualification_pin)
    packet = parent.doc(args.packet_safe, packet_pin)
    wires = parent.qualify(base,packet,scope)
    need(wires == {parent.INFERENCE_WIRE: input_pin, parent.OWNER_WIRE: key_pin}, "e447-grade-exact-e434-packet")
    need(args.inference_stage_sha256 == INFERENCE_STAGE, "e447-grade-exact-inference-stage")
    header = stable_document(safe.read(args.prediction_safe,args.prediction_safe_sha256,64_000))
    audit_header(header,args.model_receipt_sha256,args.preflight_sha256,input_pin,scope.views)
    raw_in = safe.read(args.blind_input,input_pin,4_000_000)
    vocabulary = grammar.Vocabulary(args.tokenizer_file,args.tokenizer_config)
    entries, census = grammar.census(raw_in,vocabulary,expected=scope.views,max_prompt=scope.max_context)
    preflight = stable_document(safe.read(args.preflight_safe,args.preflight_sha256,256_000))
    old_note = {"study":grammar.STUDY, "protocol_sha256":INFERENCE_PROTOCOL, "stage_sha256":INFERENCE_STAGE,
                "original_blind_input_sha256":input_pin, "parent_renderer_sha256":grammar.PARENT_RENDERER,
                "tokenizer_sha256":grammar.TOKENIZER_PIN, "tokenizer_config_sha256":grammar.CONFIG_PIN,
                "safe_aggregate_only":True, "candidate_vocabulary_is_visible_payload_only_plus_registered_constants":True,
                **census}
    need(safe.canonical(preflight)==safe.canonical(old_note), "e447-grade-independent-entire-preflight-replay")
    dp = TokenLengths(vocabulary)
    blind = {}
    for entry,row in zip(entries,safe.wire(safe.read(args.predictions,header["predictions_sha256"],8 * 1024**2),
                                          scope.views),strict=True):
        need(set(row)==parent.PREDICTION_FIELDS and row["id"]==entry.opaque_id and row["stop_reason"]=="eos"
             and type(row["generated_tokens"]) is int and 2<=row["generated_tokens"]<=grammar.CAP,
             "e447-grade-exact-blind-prediction-row-roster")
        candidate = byte_program(row["completion"],entry.grammar)
        need(candidate is not None and dp.exact_count(candidate,row["generated_tokens"]),
             "e447-grade-completion-outside-syntax-menu-or-exact-token-count")
        blind[entry.opaque_id] = row
    gen = header["generation"]
    need(gen["batches_by_width"] == census["batches_by_width"] and gen["generated_tokens"] ==
         sum(r["generated_tokens"] for r in blind.values()), "e447-grade-full-batch-and-token-reconciliation")
    return header,{e.opaque_id:e for e in entries},blind


def witness_program(operation, words, language):
    text = safe.canonical([[operation,*words]]).decode().rstrip("\n")
    return byte_program(text,language) is not None


def reference_reachability(reference, target, language, author):
    options = [[token for token in language.populated if arithmetic.numeric(token) == val] for val in reference.numeric]
    visible = all(any(not token.startswith("const_") for token in group) for group in options)
    numerical = bool(all(options))
    exact = witness_program(reference.operation, reference.literal, language)
    author_witness = False
    mismatch = numerical and not exact
    if numerical:
        need(witness_program(reference.operation, (options[0][0],options[1][0]),language),
             "e447-grade-menu-items-build-valid-program")
        for left,right in product(*options):
            built = arithmetic.Binary(reference.operation,(left,right),reference.numeric)
            outcome = arithmetic.evaluate_binary(author,built)
            if arithmetic.correct_grounded(outcome,target,reference):
                author_witness = True
                break
    need(not exact or author_witness, "e447-grade-exact-reachable-reference-executes")
    return dict(zip(FLAGS, (exact, numerical, visible, author_witness), strict=True)) | {
        "numeric_reachable_but_authored_spelling_not": mismatch,
        "numeric_operands_missing": sum(not group for group in options),
    }


def reachability(cases, entries, author):
    output = {}
    subsets = {"all_registered_cases": cases, "table": [c for c in cases if c.kind=="table"],
               "prose": [c for c in cases if c.kind=="text"]}
    checked = {}
    for case in cases:
        own = []
        for ref,target,pred in zip(case.references,case.targets,case.predictions,strict=True):
            own.append(reference_reachability(ref,target,entries[pred["id"]].grammar,author))
        checked[case.ordinal] = own
    for label, subgroup in subsets.items():
        views = [checked[c.ordinal] for c in subgroup]
        role_counts = {}
        for i,role in enumerate(parent.ROLES):
            chosen = [triplet[i] for triplet in views]
            role_counts[role] = {f: sum(item[f] for item in chosen) for f in
                                 (*FLAGS,"numeric_reachable_but_authored_spelling_not")}
            misses = Counter(x["numeric_operands_missing"] for x in chosen)
            role_counts[role]["numeric_reference_operands_missing_histogram"] = {str(n):misses[n] for n in range(3)}
        output[label] = {"cases": len(views),"roles":role_counts,
                         REACH[-1]:{flag:sum(all(row[flag] for row in v) for v in views) for flag in FLAGS}}
    return output


def owner(args, *, scope=parent.NATIVE, input_pin=parent.INPUT_PIN, key_pin=parent.KEY_PIN,
          qualification_pin=parent.QUALIFICATION,packet_pin=parent.PACKET,draws=20_000):
    protocol = verified_stage(args.grade_stage_sha256)
    need(args.output.is_absolute() and args.output.parent==args.output.parent.resolve() and not args.output.exists()
         and not args.output.is_symlink(), "e447-grade-new-owner-output")
    need((args.e429_source_safe is None)==(args.e429_exposure is None), "e447-grade-paired-sensitivity-pins")
    header, entries, predictions = blind_ingress(args,scope=scope,input_pin=input_pin,key_pin=key_pin,
                                                  qualification_pin=qualification_pin,packet_pin=packet_pin)
    author = arithmetic.load_author(args.author_code)
    # Open the reference sidecar only after the complete blind preflight and prediction stream.
    raw_key = read_bytes(args.owner_key,key_pin,8 * 1024**2)
    cases = parent.owner_join(raw_key,{key:e.input_ids for key,e in entries.items()},predictions,author,scope)
    separation = None
    if args.e429_source_safe is not None:
        source = parent.doc(args.e429_source_safe,parent.E429_SOURCE)
        exposure = parent.doc(args.e429_exposure,parent.E429_EXPOSURE,1024*1024,private=True)
        separation = parent.audit_report_separated(source,exposure,cases)
    outcomes = grade(author,cases,separation,draws=draws)
    need(outcomes["case_count"] == scope.cases and outcomes["component_count"] == scope.components,
         "e447-grade-no-denominator-change")
    output = {"study":STUDY,"inference_method":METHOD,"owner_grade_protocol_sha256":protocol,
              "owner_grade_stage_sha256":args.grade_stage_sha256,"inference_stage_sha256":INFERENCE_STAGE,
              "inference_protocol_sha256":INFERENCE_PROTOCOL,"preflight_sha256":args.preflight_sha256,
              "prediction_receipt_sha256":args.prediction_safe_sha256,"predictions_sha256":header["predictions_sha256"],
              "e434_qualification_sha256":qualification_pin,"e434_released_packet_sha256":packet_pin,
              "original_blind_input_sha256":input_pin,"author_executor_sha256":arithmetic.AUTHOR_SHA,
              "receipt_jobs":{"inference_slurm":checked_job(args.reader_job_id),"grade_slurm":checked_job(args.grade_job_id)},
              "views":scope.views,"same_e434_cases":True,"same_operand_completion_compared_to_both_targets":True,
              "owner_key_opened_only_after_complete_blind_validation":True,"aggregate_only":True,
              "e436_result_changed":False,"e429_independent_transfer_gate_changed":False,
              "lexical_reachability":reachability(cases,entries,author),
              "runtime":header["runtime"],"generation":header["generation"],**outcomes}
    return write_new(args.output,encode(output))


def main():
    p=ArgumentParser(description=__doc__)
    for flag in ("qualification-safe","packet-safe","blind-input","owner-key","preflight-safe","prediction-safe",
                 "predictions","tokenizer-file","tokenizer-config","author-code","output"):
        p.add_argument("--"+flag,type=Path,required=True)
    for flag in ("grade-stage-sha256","inference-stage-sha256","model-receipt-sha256","preflight-sha256",
                 "prediction-safe-sha256"):
        p.add_argument("--"+flag,required=True)
    for flag in ("e429-source-safe","e429-exposure"):
        p.add_argument("--"+flag,type=Path)
    p.add_argument("--reader-job-id")
    p.add_argument("--grade-job-id")
    try:
        print(owner(p.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError,KeyError,ValueError,TypeError,RuntimeError,OverflowError):
        raise SystemExit("e447-owner-grade-schema-or-custody") from None


if __name__=="__main__":
    main()

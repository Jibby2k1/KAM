"""Run E452 with the independently sealed E447 prompt and numeric-vocabulary preflight."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import fingerprint_model_e436 as model_bundle
import force_e452 as method
import grammar_e447 as grammar
import run_grammar_e447 as previous
import run_reader_e436 as base
import shape_e447 as source


ROOT = Path(__file__).resolve().parent
MANIFEST = "E452_STAGE.sha256"
FILES = {"PROSPECTIVE_E452.md", "force_e452.py", "run_e452.py", "fixture_e452.py",
         "GENERATED_E452.safe.json", "GUIDE_E452.md", "E447_GRAMMAR.sha256"}
need = source.need


def stage(expected):
    manifest = (ROOT / MANIFEST).read_bytes()
    need(source.pin(expected) and source.digest(manifest) == expected, "e452-stage-sha256")
    members = {}
    for line in manifest.decode("ascii").splitlines():
        digest,name = line.split(maxsplit=1)
        path = ROOT / name
        need(name in FILES and name not in members and source.pin(digest) and path.is_file() and not path.is_symlink()
             and source.digest(path.read_bytes())==digest, "e452-source-roster")
        members[name]=digest
    need(set(members) == FILES and members["E447_GRAMMAR.sha256"] == method.E447_STAGE
         and previous.stage(method.E447_STAGE) == method.E447_PROTOCOL, "e452-exact-parent-stage")
    return members["PROSPECTIVE_E452.md"]


def admitted(args):
    # Parent preflight is replayed under the original study and original stage identity.
    need(args.preflight_sha256 == method.E447_PREFLIGHT, "e452-exact-native-e447-preflight-pin")
    old = SimpleNamespace(blind_input=args.blind_input,tokenizer_file=args.tokenizer_file,
                          tokenizer_config=args.tokenizer_config,stage_sha256=method.E447_STAGE)
    original, vocabulary, expected = previous.prepare(old,method.E447_PROTOCOL)
    received = source.read(args.preflight_safe,args.preflight_sha256,256_000)
    need(received == source.canonical(expected), "e452-byte-exact-e447-preflight-replay")
    return method.force_entries(original), vocabulary, expected


def run(args, protocol):
    entries, vocab, coverage = admitted(args)
    need(args.model_receipt_sha256 == method.MODEL_RECEIPT, "e452-exact-e447-backbone-pin")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "e452-one-cuda")
    device = torch.cuda.get_device_properties(0)
    need(device.name == base.GPU and str(torch.__version__) == "2.8.0+cu128", "e452-exact-parent-runtime")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(436013)
    torch.set_num_threads(1)
    model_bundle.verify_receipt(args.model_receipt,args.model_receipt_sha256)
    begin = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_bundle.MODEL,local_files_only=True)
    need(tokenizer.bos_token_id == 128000 and tokenizer.eos_token_id in base.EOS, "e452-parent-tokenizer-runtime")
    model = AutoModelForCausalLM.from_pretrained(model_bundle.MODEL,dtype=torch.bfloat16,local_files_only=True,
                                                attn_implementation="sdpa").cuda().eval()
    model.requires_grad_(False)
    need(model.config.model_type == "llama" and model.config.vocab_size == 128256, "e452-parent-model-runtime")
    decode = GenerationConfig(max_new_tokens=grammar.CAP,do_sample=False,num_beams=1,pad_token_id=grammar.PAD,
                              eos_token_id=grammar.EOS,bos_token_id=128000,use_cache=True,return_dict_in_generate=False)
    torch.cuda.synchronize()
    loading = perf_counter() - begin
    torch.cuda.reset_peak_memory_stats()
    rows, batches, elapsed = previous.generated_records(model,tokenizer,entries,vocab,decode,torch)
    need(dict(batches)==coverage["batches_by_width"] and all(r["completion"]!="[]" for r in rows),
         "e452-complete-batches-and-forced-nonempty")
    prediction = b"".join(source.canonical(r) for r in rows)
    receipt = {"study":method.STUDY,"inference_method":method.METHOD,"protocol_sha256":protocol,
               "stage_sha256":args.stage_sha256,"parent_e447_inference_stage_sha256":method.E447_STAGE,
               "parent_e447_inference_protocol_sha256":method.E447_PROTOCOL,"preflight_sha256":args.preflight_sha256,
               "original_blind_input_sha256":source.SOURCE_INPUT,"reader_parent_stage_sha256":source.PARENT_STAGE,
               "model_receipt_sha256":args.model_receipt_sha256,"predictions_sha256":source.digest(prediction),
               "views":len(rows),"batch_size":base.BATCH_SIZE,"no_owner_key_opened":True,
               "complete_finite_grammar_replay_passed":True,"max_new_tokens":grammar.CAP,
               "runtime":{"torch":str(torch.__version__),"transformers":transformers.__version__,"gpu":device.name,
                          "dtype":"bfloat16","tf32":False,"attention":"sdpa","cuda":torch.version.cuda},
               "generation":{"batches_by_width":dict(batches),"stop_counts":{"eos":len(rows)},"selected_eos":grammar.EOS,
                             "model_load_s":loading,"timed_wall_s":elapsed,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                             "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                             "generated_tokens":sum(r["generated_tokens"] for r in rows)}}
    out=args.output
    need(out.is_absolute() and out.parent.resolve()==out.parent and not out.exists() and not out.is_symlink(),
         "e452-fresh-canonical-owner-output")
    out.mkdir(mode=0o700)
    sealed=source.canonical(receipt)
    previous.write_private(out/"predictions.private.jsonl",prediction)
    previous.write_private(out/"predictions.safe.json",sealed)
    return source.digest(sealed)


def main():
    cli=ArgumentParser(description=__doc__)
    for flag in ("blind-input","tokenizer-file","tokenizer-config","preflight-safe","model-receipt","output"):
        cli.add_argument("--"+flag,type=Path,required=True)
    for flag in ("stage-sha256","preflight-sha256","model-receipt-sha256"):
        cli.add_argument("--"+flag,required=True)
    args=cli.parse_args()
    try:
        protocol=stage(args.stage_sha256)
        print(run(args,protocol))
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,OverflowError) as error:
        reason=str(error)
        if type(error) is ValueError and reason.startswith(("e452-","e447-")):
            raise SystemExit(reason) from None
        raise SystemExit("e452-inference-custody-or-runtime") from None


if __name__=="__main__":
    main()

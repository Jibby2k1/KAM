"""Blind Ohio response-format scoring on the frozen native B1 Llama runtime."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from types import ModuleType


WIRE_STUDY = "kam-census-ohio-numerical-response-development-v1"
ISSUANCE_STUDY = "kam-ohio-response-format-issuance-v1"
PROTOCOL_SHA256 = "b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b"
TAPE_STUDY = "kam-census-ohio-numerical-worker-results-v1"
SAFE_STUDY = "kam-census-ohio-numerical-worker-safe-v1"
TAPE_NAME, SAFE_NAME = "response-scores.private.json", "response-worker.safe.json"
STOCK_HELPER_SHA256 = "73c0de3b7d21f8cfe21331e8fd17698f70a10d68888c199bdf15fb436b6df3b4"
ABC, PREFILL, DIRECT = "original_abc", "answer_prefill_abc", "direct_decimal"
CHOICES = {ABC:(32,33,34), PREFILL:(362,426,356)}
PREFILL_APPEND = (16533,25)
USER_HEADER = (128000,128006,882,128007,271)
ASSISTANT_SUFFIX = (128009,128006,78191,128007,271)
ABC_INSTRUCTION = (4518,279,17665,2007,323,4320,1701,362,11,426,11,477,356,627)
DECIMAL_INSTRUCTION = (4518,279,17665,2007,323,4320,449,1193,279,4495,7187,439,19016,627)
EOS, EOT, MAX_NEW = 128001,128009,10
VOCABULARY, MAX_PROMPT, FAMILIES, VIEWS = 128256,160,24,864
HEX = re.compile(r"[0-9a-f]{64}\Z",re.ASCII)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def load_stock_helper(path):
    package = ModuleType("frozen_census_ohio_stock")
    package.__file__ = str(path)
    source = path.read_bytes()
    require(sha256(source).hexdigest() == STOCK_HELPER_SHA256, "archived Ohio stock helper changed")
    exec(compile(source,str(path),"exec"),package.__dict__)
    return package


def validate_wire(wire, prefill_available):
    require(type(prefill_available) is bool, "prefill requires a sealed all-or-none availability flag")
    required_fields = {"id",ABC,DIRECT} | ({PREFILL} if prefill_available else set())
    require(type(wire) is dict and set(wire) == {"study","rows"} and wire["study"] == WIRE_STUDY
            and type(wire["rows"]) is list and len(wire["rows"]) == VIEWS,
            "three-format Ohio wire must have its exact sealed blind envelope")
    ids, original_prompts = set(), set()
    for row in wire["rows"]:
        require(type(row) is dict and set(row) == required_fields and type(row["id"]) is str
                and HEX.fullmatch(row["id"]) and row["id"] not in ids,
                "extra, duplicated, missing or owner-facing worker wire field")
        ids.add(row["id"])
        for name in required_fields-{"id"}:
            words = row[name]
            require(type(words) is list and len(USER_HEADER)+len(ABC_INSTRUCTION)+len(ASSISTANT_SUFFIX) < len(words) <= MAX_PROMPT
                    and all(type(token) is int and 0 <= token < VOCABULARY for token in words),
                    "invalid native prompt token identity or width")
        a, b = tuple(row[ABC]), tuple(row[DIRECT])
        span = len(USER_HEADER)+len(ABC_INSTRUCTION)
        require(len(DECIMAL_INSTRUCTION) == len(ABC_INSTRUCTION) and a[:span] == USER_HEADER+ABC_INSTRUCTION
                and b[:span] == USER_HEADER+DECIMAL_INSTRUCTION and a[span:] == b[span:]
                and a[-len(ASSISTANT_SUFFIX):] == ASSISTANT_SUFFIX
                and all(token < USER_HEADER[0] for token in a[span:-len(ASSISTANT_SUFFIX)]),
                "a numerical format changed native source/question/menu tokens or the exact registered wrapper")
        require(a not in original_prompts,"registered original menus must remain distinct")
        original_prompts.add(a)
        if prefill_available:
            require(tuple(row[PREFILL]) == a+PREFILL_APPEND,"fixed assistant prefill changed the original prompt")
    return wire["rows"]


def admit(args, stock):
    require(stock.owner_directory(args.wire.parent) and stock.owner_directory(args.output_dir.parent)
            and not os.path.lexists(args.output_dir),"isolated blind wire and a fresh protected output are required")
    require(all(not os.path.lexists(args.wire.parent/name) for name in stock.FORBIDDEN_WORKER_ENTRIES),
            "owner orientation must not be present in the worker directory")
    require(args.protocol_sha256 == PROTOCOL_SHA256,"unregistered Ohio numerical response prospect")
    stock.pinned_bytes(args.protocol,PROTOCOL_SHA256)
    stock.pinned_bytes(args.stage_manifest,args.stage_sha256)
    issuance = json.loads(stock.pinned_bytes(args.issuance,args.issuance_sha256), object_pairs_hook=stock.unique_fields)
    require(type(issuance) is dict and issuance.get("study") == ISSUANCE_STUDY
            and issuance.get("scope") == "Ohio outcome-disjoint engineering"
            and issuance.get("view_count") == VIEWS and issuance.get("geometry_pass") is True
            and issuance.get("reserved_old_counties") == 24 and issuance.get("old_prediction_tape_opened") is False
            and issuance.get("any_individual_records_exported") is False
            and issuance.get("protocol_sha256") == PROTOCOL_SHA256 and issuance.get("model_run") is False
            and issuance.get("texas_role_issued") is False and issuance.get("held_role_issued") is False,
            "safe issuance does not attest the frozen Ohio-only role")
    formats, artifacts = issuance.get("formats"), issuance.get("artifacts")
    require(type(formats) is dict and type(artifacts) is dict
            and formats.get("complete_families") == FAMILIES and formats.get("views_per_format") == VIEWS
            and formats.get("same_source_question_and_menu_tokens") is True
            and formats.get("abc_option_ids") == list(CHOICES[ABC])
            and formats.get("decimal_max_new_tokens") == MAX_NEW and formats.get("decimal_stop_ids") == [EOS,EOT]
            and type(formats.get("prefill_available")) is bool and artifacts.get("worker_wire_sha256") == args.wire_sha256
            and stock.is_digest(artifacts.get("owner_orientation_sha256")),
            "safe issuance format geometry or worker wire identity changed")
    prefill_available = formats["prefill_available"]
    require(formats.get("prefill_option_ids") == (list(CHOICES[PREFILL]) if prefill_available else None),
            "assistant prefill was not sealed as one exact all-or-none arm")
    raw = stock.pinned_bytes(args.wire,args.wire_sha256,private=True)
    wire = json.loads(raw, object_pairs_hook=stock.unique_fields)
    return validate_wire(wire,prefill_available),prefill_available


def letter_read(scores, choice_ids, native):
    import torch

    chosen = scores[list(choice_ids)].detach().to("cpu",copy=True)
    values = chosen.tolist()
    require(len(values) == 3 and all(math.isfinite(score) for score in values)
            and native.same_words(chosen,torch.tensor(values,dtype=torch.float32))
            and native.same_words(chosen,chosen.bfloat16().float()),
            "menu logits lost exact native BF16 word promotion during extraction")
    return {"choice_logits":values,"top1_token_id":int(scores.argmax())}


def direct_read(read,prompt):
    """Uncached B1 greedy generation, only terminating on the two registered tokens."""
    generated = []
    for _ in range(MAX_NEW):
        token = int(read(prompt+generated).argmax())
        generated.append(token)
        if token == EOS:
            return {"generated_token_ids":generated,"stop":"eos"}
        if token == EOT:
            return {"generated_token_ids":generated,"stop":"eot"}
    return {"generated_token_ids":generated,"stop":"token_cap"}


def one_row(row,read,native,*,capture=None):
    def checked(words):
        values = native.checked_logits(read(words))
        if capture is not None:
            capture.append(values.detach().to("cpu",copy=True))
        return values

    letter_arms = (ABC,PREFILL) if PREFILL in row else (ABC,)
    result = {"id":row["id"]}
    for arm in letter_arms:
        result[arm] = letter_read(checked(row[arm]),CHOICES[arm],native)
    result[DIRECT] = direct_read(checked,row[DIRECT])
    return result


def score_rows(rows,read,native):
    widths = [len(row[ABC]) for row in rows]
    short = min(range(len(rows)),key=lambda index:(widths[index],index))
    long = max(range(len(rows)),key=lambda index:(widths[index],index))
    require(short != long,"blind canary views must be distinct even at tied widths")
    records, compared = {},0
    for index in (short,long):
        first_words, second_words = [],[]
        first = one_row(rows[index],read,native,capture=first_words)
        second = one_row(rows[index],read,native,capture=second_words)
        require(len(first_words) == len(second_words) and first == second
                and all(native.same_words(a,b) for a,b in zip(first_words,second_words,strict=True)),
                "a duplicate extreme-width full response changed a native vocabulary word or stop")
        compared += VOCABULARY*len(first_words)
        records[index] = first
    for index,row in enumerate(rows):
        if index not in records:
            records[index] = one_row(row,read,native)
    return [records[index] for index in range(len(rows))],[widths[short],widths[long]],compared


def receipt_fields(args,stock,native,job_id,prefill_available,widths,compared):
    shared = stock.receipt_fields(args,native,job_id,widths)
    formats = [ABC,PREFILL,DIRECT] if prefill_available else [ABC,DIRECT]
    return shared | {
        "phase":"blind_response_formats", "formats":formats,
        "option_token_ids":{arm:list(CHOICES[arm]) for arm in formats if arm in CHOICES},
        "decimal_stop_token_ids":[EOS,EOT], "decimal_max_new_tokens":MAX_NEW, "canary_compared_words":compared,
    }


def publish(args,stock,native,job_id,prefill_available,widths,compared,records):
    require(len(records) == VIEWS,"Ohio response output requires the complete frozen blind tape")
    shared = receipt_fields(args,stock,native,job_id,prefill_available,widths,compared)
    args.output_dir.mkdir(mode=0o700)
    tape_pin = native.write_once(args.output_dir/TAPE_NAME,shared | {"study":TAPE_STUDY,"records":records})
    safe_pin = native.write_once(args.output_dir/SAFE_NAME,shared | {"study":SAFE_STUDY,"score_tape_sha256":tape_pin})
    print(safe_pin,SAFE_NAME)


def run(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from tokenizers import Tokenizer

    stock = load_stock_helper(args.stock_helper)
    rows,prefill_available = admit(args,stock)
    native = stock.load_native_helper(args.native_helper)
    job_id = os.environ.get("SLURM_JOB_ID","")
    require(stock.JOB.fullmatch(job_id) and "SLURM_ARRAY_TASK_ID" not in os.environ,
            "the blinded Ohio response role requires one registered non-array job")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "the registered single-GPU RTX stock runtime is required")
    directory = native.admit_model(args.model_root)
    tokenizer_bytes = stock.pinned_bytes(directory/"tokenizer.json",native.TOKENIZER_PIN,max_bytes=16*1024**2)
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    require(tuple(tokenizer.token_to_id(mark) for mark in ("<|end_of_text|>","<|eot_id|>")) == (EOS,EOT)
            and all(tokenizer.encode(letter,add_special_tokens=False).ids == [choice]
                    for letter,choice in zip("ABC",CHOICES[ABC],strict=True)),
            "registered native letters or decimal terminal tokens changed")
    if prefill_available:
        check_text = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nUse the supplied table.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nAnswer:"
        check_ids = tokenizer.encode(check_text,add_special_tokens=False).ids
        require(tuple(check_ids[-2:]) == PREFILL_APPEND
                and all(tokenizer.encode(check_text+letter,add_special_tokens=False).ids == check_ids+[choice]
                        for letter,choice in zip((" A"," B"," C"),CHOICES[PREFILL],strict=True)),
                "registered assistant prefill has no stable exact letter continuation")
    model = native.load_reader(directory)

    def read(tokens):
        return native.b1_last_logits(model,tokens,device="cuda",
                                     mixed_precision=lambda:torch.autocast("cuda",dtype=torch.bfloat16))

    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records,widths,compared = score_rows(rows,read,native)
    require(native.native_precision(torch) == native.REFERENCE_PRECISION,"native precision changed during scoring")
    publish(args,stock,native,job_id,prefill_available,widths,compared,records)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("wire","issuance","protocol","stage-manifest","stock-helper","native-helper","model-root","output-dir"):
        cli.add_argument(f"--{name}",type=Path,required=True)
    for name in ("wire-sha256","issuance-sha256","protocol-sha256","stage-sha256"):
        cli.add_argument(f"--{name}",required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()

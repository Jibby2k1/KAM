"""Authenticate and execute fixed frozen Llama readers for TORQUE event sets."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
import sys
from time import monotonic

from cached_e399 import decode_batch, qualify_generated
from sets_e399 import ANSWER, BATCH, BOS, CAP, IDS, WIDTHS, require, tokenizer_codebook, width


HERE=Path(__file__).resolve().parent
STUDY="kam-e399-torque-original-dev-native-event-sets-v1"
PROTOCOL="a2fbe228d506809ba07cbc50481d70e82a94fcfcca368c68edd5956f8b4e4c3c"
LOCK="bd1c531d155150545fb8ec6249e8bf81cc9820f315ca456a4ae841258ee60a36"
TECHNICAL="1e3670b8c87971e8536a4736a5f33f20128acb45345f40d323d4d0e8932d99ca"
SOURCE_BLOB="d7ac85423dd40df7c5bfeb637f801a275746858b"
CODEBOOK="c0fa020a8f9e7107094ff9d744f755106baa0a0e6ea54dadd9def5b2704d4750"
E361="aa07faf32a277553bdbeaecbff1fcc4f761903d9be8bf7b2c6f214ade506a97d"
REGISTRY="379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
METRIC="accepted-span-secondary"
SEEDS=(731201,731211,731221)
SLOTS=("0-untouched-pretrained",*(f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS for arm in ("kam","dot")))
APP_MAX=1120
MEM_MAX=80*1024**3
HEX=re.compile(r"[0-9a-f]{64}\Z")


def digest(raw):
    return sha256(raw).hexdigest()


def pin(value):
    return type(value) is str and bool(HEX.fullmatch(value))


def fields(data,names):
    return type(data) is dict and set(data)==set(names)


def insist_private(folder):
    info=folder.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid==os.getuid() and not info.st_mode&0o077,
            "TORQUE location is outside private custody")


def encode(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def read(path,max_bytes,want=None):
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as handle:
        info=os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid() and not info.st_mode&0o077
                and 0<info.st_size<=max_bytes,"TORQUE input custody/size differs")
        blob=handle.read(info.st_size+1)
    require(len(blob)==info.st_size and (want is None or digest(blob)==want),"TORQUE input hash differs")
    data=json.loads(blob)
    require(encode(data)==blob,"TORQUE input is not canonical")
    return data,digest(blob)


def write(path,data):
    payload=encode(data)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    return digest(payload)


def source_receipt(root,args,base):
    insist_private(root)
    require({p.name for p in root.iterdir()}=={"reader-receipt.json","blind-wire.json"},
            "TORQUE reader-stage allowlist differs")
    record,_=read(root/"reader-receipt.json",32768,args.receipt_sha256)
    fixed={"study":STUDY,"protocol_sha256":PROTOCOL,"source_lock_sha256":LOCK,"technical_sha256":TECHNICAL,
           "source_git_blob_sha1":SOURCE_BLOB,"tokenizer_files":base.TOKENIZER_FILES,"codebook_sha256":CODEBOOK,
           "metric_track":METRIC,"answer_key_transferred":False}
    require(fields(record,set(fixed)|{"source_sha256","rows","wire_sha256","geometry"})
            and all(record[k]==v for k,v in fixed.items()) and record["answer_key_transferred"] is False
            and pin(record["source_sha256"]) and pin(record["wire_sha256"])
            and type(record["rows"]) is int and 0<record["rows"]<=2048,"TORQUE source permission or geometry differs")
    require(len(record["geometry"])==len(WIDTHS),"TORQUE width census differs")
    for row,w in zip(record["geometry"],WIDTHS,strict=True):
        require(fields(row,("width","rows","batches")) and all(type(x) is int for x in row.values())
                and row["width"]==w and 0<=row["rows"]<=record["rows"]
                and row["batches"]==(row["rows"]+BATCH-1)//BATCH,"TORQUE admitted width row differs")
    require(sum(row["rows"] for row in record["geometry"])==record["rows"],"TORQUE reader row census differs")
    return record


def bound(args,slot,receipt):
    return {"study":STUDY,"protocol_sha256":PROTOCOL,"source_lock_sha256":LOCK,"technical_sha256":TECHNICAL,
            "stage_sha256":args.stage_sha256,"reader_receipt_sha256":args.receipt_sha256,
            "source_sha256":receipt["source_sha256"],"wire_sha256":receipt["wire_sha256"],
            "metric_track":receipt["metric_track"],"slot":slot,"model_key":SLOTS[slot]}


def verify_module_folder(directory,manifest_name,want):
    directory=directory.resolve()
    manifest=directory/manifest_name
    raw=manifest.read_bytes()
    require(digest(raw)==want and not manifest.is_symlink(),"frozen predecessor manifest changed")
    for line in raw.decode("ascii").splitlines():
        file_pin,name=line.split(maxsplit=1)
        child=directory/name
        require(pin(file_pin) and child.resolve().is_relative_to(directory) and not child.is_symlink()
                and digest(child.read_bytes())==file_pin,"frozen predecessor member changed")
    return directory


def inherit(args):
    root=verify_module_folder(args.e361,"E361_COMPUTE.sha256",E361)
    sys.path.insert(0,str(root))
    module=import_module("common_e361")
    require(Path(module.__file__).resolve()==root/"common_e361.py","frozen DREAM source shadowed")
    _e350,_stock,base=module.inherit(args)
    common,engine,load,adapters=base.load_parent(args.e314)
    abi=import_module("eval_kam_pretrained")
    require(Path(abi.__file__).resolve()==args.e314.resolve()/"engine"/"eval_kam_pretrained.py",
            "stock cached step import not exact")
    return common,engine,load,adapters,base,abi.next_logits


def guard(memory,start):
    value=memory()
    require(monotonic()-start<=APP_MAX and
            fields(value,("peak_allocated_bytes","peak_reserved_bytes")) and
            all(type(item) is int for item in value.values()) and
            0<value["peak_allocated_bytes"]<=value["peak_reserved_bytes"]<=MEM_MAX,
            "TORQUE reader time or CUDA memory limit")


def wire_lanes(path,receipt,tok):
    data,_=read(path,32*1024**2,receipt["wire_sha256"])
    require(type(data) is list and len(data)==receipt["rows"],"incomplete TORQUE wire")
    lanes={key:[] for key in WIDTHS}
    for i,row in enumerate(data):
        require(fields(row,("ordinal","tokens","positions")) and type(row["ordinal"]) is int and row["ordinal"]==i
                and type(row["positions"]) is int and 0<row["positions"]<=IDS,"TORQUE row schema changed")
        tokens=row["tokens"]
        size=width(tokens)
        require(tokens[0]==BOS and tokens[-2:]==ANSWER and not set(tokens[1:]).intersection(tok.all_special_ids),
                "TORQUE prompt token safety or suffix differs")
        lanes[size].append(row)
    for geom,(size,rows) in zip(receipt["geometry"],lanes.items(),strict=True):
        require(geom["width"]==size and geom["rows"]==len(rows),"TORQUE measured width geometry differs")
        rows.sort(key=lambda row:(len(row["tokens"]),row["ordinal"]))
    return lanes


def physical_predictions(torch, model, stack, next_logits, tok, codebook, lanes, mem, started):
    answers={}
    stats=[]
    for size,rows in lanes.items():
        times=[]
        forwards=0
        for low in range(0,len(rows),BATCH):
            guard(mem,started)
            subset=rows[low:low+BATCH]
            torch.cuda.synchronize()
            mark=monotonic()
            output=decode_batch(torch,model,stack,next_logits,subset,size,tok.pad_token_id,codebook)
            torch.cuda.synchronize()
            elapsed=monotonic()-mark
            require(0<elapsed<APP_MAX and 0<output["forwards"]<=65,"TORQUE timing/round cap differs")
            if not times:
                again=decode_batch(torch,model,stack,next_logits,subset,size,tok.pad_token_id,codebook)
                require(output==again,"TORQUE first native B8 batch not replay exact")
            times.append(elapsed)
            forwards+=output["forwards"]
            for raw,item in zip(output["rows"],subset,strict=True):
                choices=list(raw["positions"])
                require(raw["ordinal"]==item["ordinal"] and len(choices)<=CAP
                        and choices==sorted(set(choices)) and all(type(v) is int and 0<v<=item["positions"] for v in choices)
                        and raw["saturated"] is (len(choices)==CAP) and item["ordinal"] not in answers,
                        "invalid native decoded positions")
                answers[item["ordinal"]]={"ordinal":item["ordinal"],"positions":choices,"saturated":raw["saturated"]}
        stats.append({"width":size,"batches":len(times),"physical_forwards":forwards,"summed_decode_s":sum(times),
                      "first_batch_replayed_exactly":bool(times)})
    require(set(answers)==set(range(len(answers))),"TORQUE answer row census differs")
    return list(answers[i] for i in range(len(answers))),stats


def run(args):
    import torch

    started=monotonic()
    common,engine,load,_adapters,base,next_logits=inherit(args)
    cfg=common.plan()
    engine.require_runtime(cfg,torch)
    assigned=base.assigned(cfg)
    require(tuple(common.model_key(choice) for choice in assigned)==SLOTS,"assigned frozen checkpoint roster differs")
    base.verify_tokenizer(args.model/"model",cfg["tokenizer_files"])
    require(base.CHECKPOINT_REGISTRY_PIN==REGISTRY,"frozen registry changed")
    model,tok,stack,meta=load.load_checkpoint(args.model,*assigned[args.slot])
    try:
        engine.authenticate_loaded(cfg,model,tok,meta,common.pins(cfg)[SLOTS[args.slot]])
        actual=tokenizer_codebook(tok)
        local=json.loads((HERE/"codebook.json").read_bytes())
        registered=(local["empty_token_id"],local["open_token_id"],local["close_token_id"],local["comma_token_id"],
                    *local["id_token_ids"])
        require(digest((HERE/"codebook.json").read_bytes())==CODEBOOK and actual==registered
                and tok.bos_token_id==local["bos_token_id"]==BOS and local["answer_suffix"]==ANSWER,
                "TORQUE fixed grammar differs")
        mem=lambda:engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        if args.canary:
            generated=qualify_generated(torch,model,stack,next_logits,WIDTHS,tok.pad_token_id,actual)
            guard(mem,started)
            write(args.output,{"study":STUDY,"stage_sha256":args.stage_sha256,"protocol_sha256":PROTOCOL,
                    "checkpoint_registry_sha256":REGISTRY,"slot":args.slot,"model_key":SLOTS[args.slot],
                    "only_generated":True,"source_or_key_opened":False,"qualification":generated,
                    "application_s":monotonic()-started,"memory":mem(),"passed":generated["passed"]})
            return
        receipt=source_receipt(args.blind,args,base)
        evidence=bound(args,args.slot,receipt)
        generated=qualify_generated(torch,model,stack,next_logits,WIDTHS,tok.pad_token_id,actual)
        guard(mem,started)
        times={row["width"]:max(trial["seconds"] for trial in row["budget_calibration"])
               for row in generated["widths"]}
        require(set(times)==set(WIDTHS) and all(isfinite(t) and t>0 for t in times.values()),
                "TORQUE generated worst-round clocks differ")
        estimate=monotonic()-started+1.25*sum((b["batches"]+1)*times[b["width"]]
                    for b in receipt["geometry"] if b["batches"])+45.
        require(generated["passed"] and estimate<APP_MAX,"TORQUE generated timing or fidelity denied native opens")
        out=args.results/f"run-{args.slot:02d}"
        out.mkdir(mode=0o700)
        admission=write(out/"admission.json",evidence|{"generated":generated,"projected_s":estimate,
                       "native_wire_opened_before_admission":False,"memory":mem()})
        lanes=wire_lanes(args.blind/"blind-wire.json",receipt,tok)
        rows,stats=physical_predictions(torch,model,stack,next_logits,tok,actual,lanes,mem,started)
        require(len(rows)==receipt["rows"],"TORQUE prediction denominator differs")
        guard(mem,started)
        prediction=write(out/"predictions.json",evidence|{
            "rows":rows,"by_width":stats,"admission_sha256":admission,"checkpoint_registry_sha256":REGISTRY,
            "adapter_sha256":meta["adapter_sha256"],"stock_fingerprint_sha256":digest(meta["model_fingerprints"].encode()),
            "memory":mem(),"application_s":monotonic()-started})
        terminal=write(out/"terminal.json",evidence|{"status":"complete","admission_sha256":admission,
            "predictions_sha256":prediction,"rows":len(rows),"answer_key_accessed":False})
        print(terminal)
    finally:
        stack.close()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("model","e361","e350","e346","e334","e314"):
        parser.add_argument("--"+key,type=Path,required=True)
    for key in ("blind","results","output"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--slot",type=int,choices=range(7),required=True)
    parser.add_argument("--canary",action="store_true")
    args=parser.parse_args()
    require((args.canary and args.output is not None and args.blind is args.results is None and args.receipt_sha256 is None)
            or (not args.canary and args.output is None and args.blind is not None and args.results is not None
                and pin(args.receipt_sha256)),"TORQUE generated and native custody endpoints overlap")
    verify_module_folder(HERE,"E399_READER.sha256",args.stage_sha256)
    run(args)

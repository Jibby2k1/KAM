"""Admit all seven TORQUE prediction scopes before checking their numeric answer sets."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
import json

from read_e399 import (APP_MAX, CAP, IDS, LOCK, MEM_MAX, METRIC, PROTOCOL, REGISTRY,
                       SLOTS, STUDY, WIDTHS, bound, digest, fields, insist_private, pin,
                       read, require, source_receipt, verify_module_folder, write)

HERE=Path(__file__).resolve().parent
FILES={"admission.json","predictions.json","terminal.json"}
GEN_GATES={"first_action_exact","complete_path_exact","cached_repeat_exact","forced_path_exact"}


def exact(row,data):
    return type(row) is dict and all(row.get(key)==value for key,value in data.items())


def finite(v):
    return type(v) in (float,int) and isfinite(v)


def memory(row):
    return fields(row,("peak_allocated_bytes","peak_reserved_bytes")) and all(type(v) is int for v in row.values()) and (
        0<row["peak_allocated_bytes"]<=row["peak_reserved_bytes"]<=MEM_MAX)


def grade(path,args):
    require(digest((HERE/"SOURCE_LOCK_E399.json").read_bytes())==LOCK,"source custody spec changed")
    source=json.loads((HERE/"SOURCE_LOCK_E399.json").read_bytes())
    scope=SimpleNamespace(TOKENIZER_FILES=source["reader"]["tokenizer_files"])
    receipt=source_receipt(args.blind,args,scope)
    insist_private(path)
    found=[]
    children=[path/f"run-{i:02d}" for i in range(7)]
    require({p.name for p in path.iterdir()}=={p.name for p in children},"TORQUE output runs missing or extended")
    for slot,child in enumerate(children):
        insist_private(child)
        require({p.name for p in child.iterdir()}==FILES,"TORQUE sealed reader files incomplete")
        terminal,sha=read(child/"terminal.json",32768)
        expected=bound(args,slot,receipt)
        require(fields(terminal,set(expected)|{"status","rows","answer_key_accessed","admission_sha256",
                "predictions_sha256"}) and exact(terminal,expected|{"status":"complete","rows":receipt["rows"]})
                and terminal["answer_key_accessed"] is False and pin(terminal["admission_sha256"])
                and pin(terminal["predictions_sha256"]),"TORQUE terminal not admitted")
        found.append((child,terminal,sha,expected))

    result=[]
    for child,terminal,sha,expected in found:
        admission,_=read(child/"admission.json",32768,terminal["admission_sha256"])
        require(fields(admission,set(expected)|{"generated","projected_s","native_wire_opened_before_admission","memory"})
                and exact(admission,expected) and memory(admission["memory"])
                and admission["native_wire_opened_before_admission"] is False and finite(admission["projected_s"])
                and 0<admission["projected_s"]<APP_MAX,"TORQUE admission metadata incomplete")
        generated=admission["generated"]
        require(fields(generated,("passed","widths")) and generated["passed"] is True
                and [r["width"] for r in generated["widths"]]==list(WIDTHS)
                and all(all(row.get(key) is True for key in GEN_GATES) for row in generated["widths"]),
                "TORQUE complete generated qualification absent")
        rows,_=read(child/"predictions.json",4*1024**2,terminal["predictions_sha256"])
        require(fields(rows,set(expected)|{"rows","by_width","admission_sha256","checkpoint_registry_sha256",
                  "adapter_sha256","stock_fingerprint_sha256","memory","application_s"})
                and exact(rows,expected|{"admission_sha256":terminal["admission_sha256"],
                                        "checkpoint_registry_sha256":REGISTRY})
                and memory(rows["memory"]) and pin(rows["stock_fingerprint_sha256"]) and
                (rows["adapter_sha256"] is None if expected["slot"]==0 else pin(rows["adapter_sha256"]))
                and finite(rows["application_s"]) and 0<rows["application_s"]<=APP_MAX,"TORQUE reader receipt differs")
        require(type(rows["rows"]) is list and len(rows["rows"])==receipt["rows"],"TORQUE answer count differs")
        saturation=0
        for number,row in enumerate(rows["rows"]):
            require(fields(row,("ordinal","positions","saturated")) and type(row["ordinal"]) is int
                    and row["ordinal"]==number and type(row["positions"]) is list
                    and len(row["positions"])<=CAP and all(type(x) is int and 0<x<=IDS for x in row["positions"])
                    and sorted(set(row["positions"]))==row["positions"]
                    and row["saturated"] is (len(row["positions"])==CAP),"TORQUE illegal numeric answer set")
            saturation+=int(row["saturated"])
        require(len(rows["by_width"])==len(WIDTHS),"TORQUE timing roster differs")
        for rec,geometry in zip(rows["by_width"],receipt["geometry"],strict=True):
            require(fields(rec,("width","batches","physical_forwards","summed_decode_s","first_batch_replayed_exactly"))
                    and exact(rec,{key:geometry[key] for key in ("width","batches")})
                    and type(rec["physical_forwards"]) is int
                    and geometry["batches"]<=rec["physical_forwards"]<=65*geometry["batches"]
                    and finite(rec["summed_decode_s"]) and rec["summed_decode_s"]>=0
                    and rec["first_batch_replayed_exactly"] is bool(geometry["batches"]),
                    "TORQUE per-width bundle differs")
        result.append({"slot":expected["slot"],"model_key":expected["model_key"],"terminal_sha256":sha,
                       "predictions_sha256":terminal["predictions_sha256"],"admission_sha256":terminal["admission_sha256"],
                       "adapter_sha256":rows["adapter_sha256"],"stock_fingerprint_sha256":rows["stock_fingerprint_sha256"],
                       "saturated_rows":saturation,"application_s":rows["application_s"],"memory":rows["memory"],
                       "by_width":rows["by_width"],"generated_projected_s":admission["projected_s"]})
    require(len({r["stock_fingerprint_sha256"] for r in result})==1
            and len({r["adapter_sha256"] for r in result[1:]})==6,"TORQUE matched model identities differ")
    safe={"study":STUDY,"protocol_sha256":PROTOCOL,"stage_sha256":args.stage_sha256,
          "reader_receipt_sha256":args.receipt_sha256,"source_sha256":receipt["source_sha256"],
          "wire_sha256":receipt["wire_sha256"],"rows":receipt["rows"],"checkpoint_registry_sha256":REGISTRY,
          "metric_track":METRIC,"all_seven_complete":True,"terminals_checked_before_any_numeric_answer":True,
          "no_source_labels_accessed":True,"no_per_item_answer_exported":True,"readers":result}
    return safe


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("blind","results","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("stage-sha256","receipt-sha256"):
        p.add_argument("--"+name,required=True)
    args=p.parse_args()
    verify_module_folder(HERE,"E399_READER.sha256",args.stage_sha256)
    print(write(args.output,grade(args.results,args)))

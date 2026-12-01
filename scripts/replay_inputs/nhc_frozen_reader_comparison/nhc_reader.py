"""Score held-out issuer-cutoff and numeric choices on a frozen forecast bank."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
PANELS={"development":2,"test":27}
ROLES=("support","wind_value")
CUTOFFS=("before","after")
SEEDS=(731201,731211,731221)
ARMS=("kam","dot")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,value):
    with path.open("x") as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")


def external(path):
    spec=importlib.util.spec_from_file_location("retrosheet_frozen_reader",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def geometry(pairs, n):
    assert len(pairs)==n and len({x["pair_id"] for x in pairs})==n
    seen=set()
    for pair in pairs:
        assert len(pair["views"])==32 and len({v["id"] for v in pair["views"]})==32
        assert isinstance(pair["block"],str) and pair["block"]
        axes=set()
        for view in pair["views"]:
            assert set(view)=={"id","prompt","storm_slot","question","cutoff","record_order","option_order","alignment"}
            assert view["id"] not in seen and view["alignment"] in (-1,1)
            assert isinstance(view["prompt"],str) and view["prompt"]
            assert view["storm_slot"] in (0,1) and view["question"] in ROLES and view["cutoff"] in CUTOFFS
            assert view["record_order"] in (0,1) and view["option_order"] in (0,1)
            axes.add(tuple(view[k] for k in ("storm_slot","question","cutoff","record_order","option_order")))
            seen.add(view["id"])
        assert len(axes)==32
    return len(seen)


def prepare(source, output, receipt, expected_admission, helper, metal, cuda, pins):
    os.umask(0o077)
    assert digest(receipt)==expected_admission
    admission=read(receipt)
    assert admission["source_qualification_sha256"]==read(HERE/"protocol.json")["source_receipt_sha256"]
    assert admission["no_model_run"] and admission["separate_blind_and_truth_connected_only_by_opaque_ids"]
    by_kind={}
    counts={}
    for kind in ("blind","truth"):
        files={}
        for panel,n in PANELS.items():
            p=source/kind/(panel+".json")
            if kind=="blind":
                counts[panel]=geometry(read(p),n)
            files[panel]=digest(p)
            commitment=admission["private_commitments"][f"{kind}/{panel}.json"]
            assert commitment["sha256"]==files[panel] and commitment["bytes"]==p.stat().st_size
        by_kind[kind]=files
    lock={"admission_sha256":expected_admission,"protocol_sha256":digest(HERE/"protocol.json"),
          "runner_sha256":digest(Path(__file__)),"shared_reader_code_sha256":digest(helper),
          "grade_sha256":digest(HERE/"nhc_grade.py"),
          "upstream_loader_sha256":{"metal":digest(metal),"cuda":digest(cuda)},
          "adapter_pins":read(pins),"counts":counts,**by_kind}
    for dest in output:
        dest.mkdir(mode=0o700)
        for kind in by_kind:
            (dest/kind).mkdir(mode=0o700)
            for panel in PANELS:
                p=source/kind/(panel+".json")
                copyfile(p,dest/kind/p.name)
        copyfile(receipt,dest/"source-admission.json")
        write(dest/"trial-lock.json",lock)
    print({"assignments":sum(PANELS.values()),"views":sum(counts.values()),"stages":len(output)},flush=True)


def lock(work):
    pinned=read(work/"trial-lock.json")
    assert pinned["protocol_sha256"]==digest(HERE/"protocol.json") and pinned["runner_sha256"]==digest(Path(__file__))
    assert pinned["admission_sha256"]==digest(work/"source-admission.json")
    return pinned


def device_reader(backend, helper, loader, model):
    api=external(helper)
    if backend=="cuda":
        class Reader(api.CudaReader):
            def encode(self,prompt):
                text=self.codec.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                                    add_generation_prompt=True)
                ids=self.codec.encode(text,add_special_tokens=False)
                assert 0<len(ids)<=2048
                for letter,value in zip("ABC",self.labels,strict=True):
                    assert self.codec.encode(text+letter,add_special_tokens=False)==ids+[value]
                return ids
    else:
        class Reader(api.MetalReader):
            def read(self,prompts,full_reference=False):
                ids=[]
                for prompt in prompts:
                    text=self.codec.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                                        add_generation_prompt=True,enable_thinking=False)
                    seq=self.codec.encode(text,add_special_tokens=False)
                    assert 0<len(seq)<=2048
                    for letter,id_ in zip("ABC",self.label_ids,strict=True):
                        assert self.codec.encode(text+letter,add_special_tokens=False)==seq+[id_]
                    ids.append(seq)
                return self.reader.read(ids,full_reference=full_reference),[len(seq) for seq in ids]
    return Reader(loader,model),api


def score(work,backend,helper,loader,model):
    os.umask(0o077)
    pre=lock(work)
    assert pre["shared_reader_code_sha256"]==digest(helper) and pre["upstream_loader_sha256"][backend]==digest(loader)
    reader,shared=device_reader(backend,helper,loader,model)
    assignments=[("untouched",None,"untouched")]
    if backend=="cuda":
        from kam_adapter_preservation import digest as file_digest, key
        assignments.extend((arm,s,f"{arm}-{s}") for s in SEEDS for arm in ARMS)
        for arm,s,tag in assignments[1:]:
            assert pre["adapter_pins"][tag]==file_digest(model/f"adapter-{key(s,shared.RECIPE,arm)}.pt")
    checks={}
    for arm,s,tag in assignments:
        with reader.checkpoint(arm,s):
            checks[tag]=shared.canary(reader)
    write(work/"generated-projection.json",checks)
    files={}
    for arm,s,tag in assignments:
        out={}
        durations={}
        with reader.checkpoint(arm,s) as basis:
            meta=basis
            for panel,n in PANELS.items():
                p=work/"blind"/(panel+".json")
                assert digest(p)==pre["blind"][panel]
                rows=read(p)
                assert geometry(rows,n)==pre["counts"][panel]
                start=perf_counter()
                scored=[]
                timings=[]
                for pair in rows:
                    record=[]
                    for offset in range(0,32,4):
                        chunk=pair["views"][offset:offset+4]
                        z,widths=reader.read([v["prompt"] for v in chunk])
                        assert z.shape==(4,3) and np.isfinite(z).all()
                        record.extend({"id":v["id"],"raw_ab":[float(q[0]),float(q[1])],"tokens":length}
                                      for v,q,length in zip(chunk,z,widths,strict=True))
                        timings.extend(widths)
                    scored.append({"pair_id":pair["pair_id"],"block":pair["block"],"views":record})
                out[panel]=scored
                seconds=perf_counter()-start
                durations[panel]={"elapsed_seconds":seconds,"tokens":sum(timings),
                                  "min_tokens":min(timings),"max_tokens":max(timings)}
        name=work/(f"private-{tag}.json")
        write(name,{"model":meta,"runtime":reader.runtime,"timing":durations,"panels":out})
        files[tag]=digest(name)
        print("Completed",tag,flush=True)
    write(work/"score-seal.json",{"backend":backend,"trial_lock_sha256":digest(work/"trial-lock.json"),
                                 "generated_sha256":digest(work/"generated-projection.json"),
                                 "raw_score_sha256":files,"opened_truth":False})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="phase",required=True)
    a=sub.add_parser("prepare")
    for item in ("source","receipt","helper","metal","cuda","pins"):
        a.add_argument(f"--{item}",type=Path,required=True)
    a.add_argument("--expected-admission",required=True)
    a.add_argument("--output",nargs="+",type=Path,required=True)
    b=sub.add_parser("score")
    for item in ("work","helper","loader","model"):
        b.add_argument(f"--{item}",type=Path,required=True)
    b.add_argument("--backend",choices=("cuda","metal"),required=True)
    p=parser.parse_args()
    if p.phase=="prepare":
        prepare(p.source,p.output,p.receipt,p.expected_admission,p.helper,p.metal,p.cuda,p.pins)
    else:
        score(p.work,p.backend,p.helper,p.loader,p.model)

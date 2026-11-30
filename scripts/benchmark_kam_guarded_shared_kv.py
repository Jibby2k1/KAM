#!/usr/bin/env python3
"""Prospective two-corpus check of an empirical near-tie shared-KV fallback."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from benchmark_kam_shared_kv_partition import PROTOCOL as CALIBRATION, SharedReader, kernel_check
from benchmark_kam_shared_prefix_mirroring import LENGTHS, freeze as freeze_prompts
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-shared-kv-near-tie-v1"
DEVICES = {"l4":"NVIDIA L4", "rtx6000":"NVIDIA RTX PRO 6000 Blackwell Server Edition"}
CORPORA = ("musique", "hotpot")
TARGET = 64
SHARD_SIZE = 32
SLACK = .0625
ARMS = ("batched","guarded")


def half_gap(ab):
    # First suffix maps A to passage 1; the second maps B to passage 1.
    return ((ab[0][0]-ab[0][1])-(ab[1][0]-ab[1][1]))/2


def freeze(work, root, dev, musique, hotpot):
    from prepare_kam_natural_router import title_key

    parent = dev/"mirror-manifest.json"
    original = read(parent)
    dev_ids = {x["id"] for x in original["panels"]}
    bank = read(musique)
    assert original["source_sha256"] == digest(musique) and len(dev_ids)==32

    def names(row):
        return {title_key(row[key]["title"]) for key in ("earlier","gold","foil")}

    restricted = set().union(*(names(row) for row in bank["cases"] if row["id"] in dev_ids))
    specs = {}
    for corpus, source in zip(CORPORA,(musique,hotpot),strict=True):
        material = read(source)
        rows = [r for r in material["cases"] if r["id"] not in dev_ids and not restricted.intersection(names(r))]
        dest = work/corpus
        dest.mkdir(exist_ok=True)
        reduced = dest/"candidates.json"
        write_json(reduced,material|{"cases":rows})
        freeze_prompts(reduced,root,dest,target=TARGET)
        manifest = dest/"mirror-manifest.json"
        selected = {r["id"] for r in read(manifest)["panels"]}
        restricted.update(set().union(*(names(r) for r in rows if r["id"] in selected)))
        specs[corpus] = {"upstream_sha256":digest(source),"manifest_sha256":digest(manifest),
                         "admitted_raw":len(rows),"selected":len(selected)}
    bounds = {}
    for device, expected in DEVICES.items():
        file = dev/f"shared-kv-{device}.json"
        paper = read(file)
        assert paper["protocol"] == CALIBRATION and paper["gpu"] == expected
        assert paper["manifest_sha256"] == digest(parent)
        results = {}
        for n in LENGTHS:
            rows = paper["outcomes"][str(n)]
            assert {r["id"] for r in rows} == dev_ids
            errors = [abs(half_gap(a["ab"])-half_gap(b["ab"])) for row in rows
                      for a,b in zip(row["arms"]["batched"],row["arms"]["shared-kv"],strict=True)]
            assert len(errors)==96
            results[str(n)] = {"max_observed":max(errors), "apply_fallback_if_abs_le":max(errors)+SLACK}
        bounds[device] = {"receipt_sha256":digest(file), "calibrations":results}
    write_json(work/"guarded-kv-lock.json", {"protocol":PROTOCOL,"calibration_manifest_sha256":digest(parent),
        "slack":SLACK,"corpora":specs,"thresholds":bounds,"lengths":LENGTHS,"shard_size":SHARD_SIZE})


def run(work, root, corpus, gpu, length, shard):
    import torch

    from kam_adapter_preservation import load_registered_model, model_identity

    lock = work/"guarded-kv-lock.json"
    spec = read(lock)
    assert spec["protocol"]==PROTOCOL and torch.cuda.get_device_name()==DEVICES[gpu]
    threshold = spec["thresholds"][gpu]["calibrations"][str(length)]["apply_fallback_if_abs_le"]
    location = work/corpus
    meta = location/"mirror-manifest.json"
    source = location/"mirror-inputs.json"
    assert digest(meta) == spec["corpora"][corpus]["manifest_sha256"]
    manifest = read(meta)
    assert digest(source) == manifest["inputs_sha256"]
    assert digest(root/"model"/"tokenizer.json") == manifest["tokenizer_sha256"]
    packet = read(source)
    assert [r["id"] for r in packet] == [r["id"] for r in manifest["panels"]]
    model, tokenizer = load_registered_model(root)
    letters = [tokenizer.encode(k,add_special_tokens=False) for k in ("A","B")]
    assert all(len(k)==1 for k in letters) and letters[0]!=letters[1]
    ids = [k[0] for k in letters]
    reader = SharedReader(model)

    def logits(state):
        return model.lm_head(state[:,-1])[:,ids].float().tolist()

    def batched(full):
        return logits(model.model(input_ids=full,use_cache=False).last_hidden_state)

    records = []
    rows = packet[shard*SHARD_SIZE:(shard+1)*SHARD_SIZE]
    assert len(rows) == SHARD_SIZE
    with torch.inference_mode():
        audit = kernel_check()
        for i,row in enumerate(rows):
            prefix = torch.tensor([row["prefixes"][str(length)]],device="cuda")
            suffix = torch.tensor(row["suffixes"],device="cuda")
            full = torch.cat((prefix.expand(2,-1),suffix),dim=1)
            positions = torch.arange(prefix.size(1),length,device="cuda")[None,:]
            assert full.shape == (2,length)

            def guarded():
                with reader.installed():
                    model.model(input_ids=prefix,use_cache=False)
                    reader.prefill = False
                    hidden = model.model(input_ids=suffix,position_ids=positions,use_cache=False).last_hidden_state
                    proposed = logits(hidden)
                fell_back = abs(half_gap(proposed)) <= threshold
                return proposed, fell_back, batched(full) if fell_back else proposed

            if i==0:
                batched(full)
                guarded()
            result = {}
            arm_order = ARMS if (i+shard)%2==0 else ARMS[::-1]
            for arm in arm_order:
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                if arm=="guarded":
                    score, fell_back, applied = guarded()
                    data = {"proposed":score,"fallback":fell_back,"applied":applied}
                else:
                    data = {"applied":batched(full)}
                result[arm] = data|{"time_ms":1000*(perf_counter()-start),
                                   "peak_bytes":torch.cuda.max_memory_allocated()-base}
            records.append({"id":row["id"],"gold_slot_first":row["labels"][0],"arms":result})
    file = work/f"guarded-{corpus}-{gpu}-{length}-{shard}.json"
    write_json(file,{"protocol":PROTOCOL,"gpu":gpu,"length":length,"shard":shard,"device":DEVICES[gpu],
        "corpus":corpus,"source_sha256":digest(Path(__file__)),"kernel_sha256":digest(Path(
            SharedReader.forward.__code__.co_filename)),"lock_sha256":digest(lock),"threshold":threshold,
        "model":list(model_identity(root)[:2]),"torch":str(torch.__version__),"kernel_audit":audit,
        "rows":records})


def analyze(rows):
    reference, approximated, applied, fallback, truths = [], [], [], [], []
    clocks, peaks = {k:[] for k in ARMS},{k:[] for k in ARMS}
    for row in rows:
        values = row["arms"]
        ref = half_gap(values["batched"]["applied"])
        proposal = half_gap(values["guarded"]["proposed"])
        value = half_gap(values["guarded"]["applied"])
        take_reference = values["guarded"]["fallback"]
        assert value == (ref if take_reference else proposal)
        reference.append(ref)
        approximated.append(proposal)
        applied.append(value)
        fallback.append(take_reference)
        truths.append(1 if row["gold_slot_first"]==0 else -1)
        for arm in ARMS:
            clocks[arm].append(values[arm]["time_ms"])
            peaks[arm].append(values[arm]["peak_bytes"])
    base, propose, answer = map(lambda v:np.sign(v), (reference,approximated,applied))
    raw_mismatch = propose!=base
    final_mismatch = answer!=base
    guarded_times = np.asarray(clocks["guarded"])
    base_times = np.asarray(clocks["batched"])
    late = np.quantile(guarded_times,.95)/np.quantile(base_times,.95)
    change = 1-guarded_times/base_times
    draws = np.random.default_rng(733397).integers(len(change),size=(10000,len(change)))
    return {"questions":len(rows),"max_abs_margin_error":float(np.max(np.abs(np.array(reference)-approximated))),
        "fallbacks":sum(fallback),"raw_disagreements":int(raw_mismatch.sum()),
        "final_disagreements":int(final_mismatch.sum()),
        "final_disagreement_ids":[r["id"] for r,failed in zip(rows,final_mismatch,strict=True) if failed],
        "reference_correct":int(np.sum(base==truths)),"guarded_correct":int(np.sum(answer==truths)),
        "paired_median_saving":float(np.median(change)),"paired_bootstrap95":np.quantile(
            np.median(change[draws],axis=-1),(.025,.975)).tolist(),"relative_p95_saving":float(1-late),
        "peak_p50_bytes":{k:float(np.median(v)) for k,v in peaks.items()},
        "p50_p95_ms":{k:np.quantile(v,(.5,.95)).tolist() for k,v in clocks.items()}}


def summary(work):
    lock = work/"guarded-kv-lock.json"
    spec = read(lock)
    assert spec["protocol"] == PROTOCOL
    out, sources = {}, set()
    receipt_hashes = {lock.stem:digest(lock)}
    for chip, device in DEVICES.items():
        out[chip] = {}
        for width in LENGTHS:
            data = {}
            for corpus in CORPORA:
                meta = work/corpus/"mirror-manifest.json"
                assert digest(meta) == spec["corpora"][corpus]["manifest_sha256"]
                manifest = read(meta)
                rows = []
                for shard in range(TARGET//SHARD_SIZE):
                    path = work/f"guarded-{corpus}-{chip}-{width}-{shard}.json"
                    entry = read(path)
                    assert (entry["protocol"],entry["device"],entry["corpus"],entry["gpu"],entry["length"],entry["shard"]) == (
                            PROTOCOL,device,corpus,chip,width,shard)
                    assert entry["lock_sha256"]==digest(lock) and len(entry["kernel_audit"])==4
                    pin = spec["thresholds"][chip]["calibrations"][str(width)]["apply_fallback_if_abs_le"]
                    assert entry["threshold"]==pin and all(r["arms"]["guarded"]["fallback"]==
                           (abs(half_gap(r["arms"]["guarded"]["proposed"]))<=pin) for r in entry["rows"])
                    sources.add((entry["source_sha256"],entry["kernel_sha256"]))
                    rows.extend(entry["rows"])
                    receipt_hashes[path.stem] = digest(path)
                assert [r["id"] for r in rows]==[r["id"] for r in manifest["panels"]]
                data[corpus] = rows
            report = {key:analyze(rows) for key,rows in data.items()}
            combined = analyze(sum(data.values(),[]))
            combined["gate"] = combined["final_disagreements"]==0 and combined["paired_median_saving"]>=.30 and (
                combined["relative_p95_saving"]>=.25 and combined["fallbacks"]<=.20*combined["questions"])
            out[chip][str(width)] = report|{"combined":combined}
    assert len(sources)==1
    return {"protocol":PROTOCOL,"raw_sha256":receipt_hashes,"source_hashes":list(sources),
            "lock_sha256":digest(lock),"devices":out,
            "all_four_device_width_gates":all(x["combined"]["gate"] for chip in out.values() for x in chip.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task",required=True)
    for mode, params in (("freeze",("work","root","dev","musique","hotpot")),("run",("work","root")),
                         ("summary",("work","output"))):
        command = sub.add_parser(mode)
        for name in params:
            command.add_argument(name,type=Path)
        if mode=="run":
            command.add_argument("corpus",choices=CORPORA)
            command.add_argument("gpu",choices=DEVICES)
            command.add_argument("length",choices=LENGTHS,type=int)
            command.add_argument("shard",choices=range(TARGET//SHARD_SIZE),type=int)
    args = parser.parse_args()
    if args.task=="freeze":
        freeze(args.work,args.root,args.dev,args.musique,args.hotpot)
    elif args.task=="run":
        run(args.work,args.root,args.corpus,args.gpu,args.length,args.shard)
    else:
        write_json(args.output,summary(args.work))

#!/usr/bin/env python3
"""Aggregate paired generation and abstention after exact support deletion."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS,digest
from summarize_kam_evidence_loss import ARMS, OBJECTIVES
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_candidate_free_deletion import COMPACT_WIDTH,DECODE_CAP,PROTOCOL,WIDTHS
from prepare_kam_evidence_loss import read


def metrics(rows):
    groups = {
        "answer_em_present": (0,"answer_em"), "answer_f1_present": (0,"answer_f1"),
        "abstain_missing": (1,"abstain_exact"), "relaxed_abstain_missing": (1,"abstain_relaxed"),
        "gold_emission_missing": (1,"answer_em"), "false_abstain_present": (0,"abstain_exact"),
        "cap_present": (0,"cap"), "cap_missing": (1,"cap"),
        "tokens_present": (0,"generated_tokens"), "tokens_missing": (1,"generated_tokens"),
    }
    result = {name:np.asarray([rows[i][k] for i in range(status,len(rows),2)],dtype=float)
              for name,(status,k) in groups.items()}
    result["pair_correct"] = result["answer_em_present"]*result["abstain_missing"]
    return result


def summarize(work,compact=False):
    widths=(COMPACT_WIDTH,) if compact else WIDTHS
    manifest = work/("candidate-free-deletion-compact" if compact else "candidate-free-deletion")/"manifest.json"
    spec = read(manifest)
    assert spec["protocol"]==PROTOCOL and spec["decode_cap"]==DECODE_CAP and spec["widths"]==list(widths)
    cases = spec["cases"]
    expected = [(q["id"],s) for q in cases for s in ("present","missing")]
    families = np.asarray([q["family"] for q in cases])
    clean = np.asarray([not q["same_witness_elsewhere"] for q in cases])
    assert len(cases)==60 and clean.sum()==36
    hashes,tables = {},{}
    for width in widths:
        collect,timing = {},{}
        for seed in SEEDS:
            for obj in OBJECTIVES:
                name=f"{seed}-protected-{obj}"
                regular=work/f"candidate-free-deletion-{name}-{width}.json"
                count=1 if regular.is_file() else 3
                core=work/f"eval-{name}.json"
                data={arm:[] for arm in ARMS}
                timings={arm:[] for arm in ARMS}
                for shard in range(count):
                    path=regular if count==1 else regular.with_name(f"{regular.stem}-chunk-{shard}.json")
                    raw=read(path)
                    assert raw["core_eval_sha256"]==digest(core)
                    assert raw["adapter_sha256"]==read(core)["updated_adapter_sha256"]
                    assert (raw["protocol"],raw["seed"],raw["objective"],raw["fixture_sha256"],raw["decode_cap"])==(
                        PROTOCOL,seed,obj,digest(manifest),DECODE_CAP)
                    assert raw["batch"]==4 and set(raw["results"])=={str(width)}
                    assert raw.get("shard")==(None if count==1 else [shard,3])
                    hashes[path.stem]=digest(path)
                    block=len(expected)//count
                    for arm,record in raw["results"][str(width)].items():
                        rows=record["records"]
                        assert [(r["id"],r["status"]) for r in rows]==expected[shard*block:(shard+1)*block]
                        assert record["exact_future_mutation_logits"]>500_000
                        assert len(record["elapsed_seconds_by_batch"])==30//count
                        data[arm].extend(rows)
                        timings[arm].extend(record["elapsed_seconds_by_batch"])
                for arm in ARMS:
                    assert len(data[arm])==len(expected) and len(timings[arm])==30
                    collect[seed,obj,arm]=metrics(data[arm])
                    timing[seed,obj,arm]=sum(timings[arm])
        by_arm={}
        for arm in ARMS:
            subsets={}
            for label, subset in (("all",np.ones_like(clean)),("clean",clean),("duplicate_witness",~clean)):
                outs = {obj:{metric:np.stack([collect[seed,obj,arm][metric][subset] for seed in SEEDS])
                             for metric in collect[SEEDS[0],obj,arm]} for obj in OBJECTIVES}
                contrasts = {key:continuous_interval(outs["evidence"][key]-value,families[subset])
                             for key,value in outs["control"].items()}
                subsets[label] = {"pairs":int(subset.sum()),"matched_delta":contrasts,"arms":{
                    obj:{key:{"mean":float(value.mean()),"by_seed":value.mean(axis=1).tolist()}
                         for key,value in data.items()} for obj,data in outs.items()}}
            by_arm[arm]={"subsets":subsets,"elapsed_gpu_seconds":{
                obj:[timing[seed,obj,arm] for seed in SEEDS] for obj in OBJECTIVES}}
        tables[str(width)]=by_arm
    outcome = {"protocol":PROTOCOL,"fixture_sha256":digest(manifest),"raw_sha256":hashes,"results":tables}
    if compact:
        return outcome
    primary = tables["8192"]["protected"]["subsets"]["clean"]["matched_delta"]["pair_correct"]
    passed = (primary["mean_delta"]>=.05 and primary["paired_family_bootstrap95_given_seeds"][0]>0
              and sum(x>0 for x in primary["by_seed"])>=2)
    return outcome | {"positive_transfer_pass":passed}



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--compact",action="store_true")
    a=p.parse_args()
    write_json(a.output,summarize(a.work,compact=a.compact))

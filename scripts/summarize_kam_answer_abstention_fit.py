#!/usr/bin/env python3
"""Verify and compare matched grounded-generation and native-transfer results."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_answer_abstention_fit import AUX_WEIGHT, OBJECTIVES, PROTOCOL
from prepare_kam_evidence_loss import read
from prepare_kam_native_generation import CHUNKS, PROTOCOL as NATIVE, WIDTH as NATIVE_WIDTH
from summarize_kam_candidate_free_deletion import metrics

ARMS = ("flash","protected")
COEFFICIENTS = {"control":[0.,0.],"answer_only":[1.,0.],"answer_and_abstention":[.5,.5]}
MATCHED = ("fit_fixture_sha256","fit_exposure_sha256","teacher_sha256","warm_adapter_sha256",
           "warm_parameter_sha256","training_manifest_sha256","exposure_sha256","aux_weight","labels")
GROUNDED = "answer_and_abstention"
COMPARATORS = ("control","answer_only")
PORTIONS = {
    4096:((0,120),),
    8192:((0,40),(40,80),(80,120)),
}


def receipts(work,manifest):
    keys={}
    records={}
    hashes={}
    fit_hash=digest(manifest)
    for seed in SEEDS:
        peers=[]
        for arm in OBJECTIVES:
            path=work/f"answer-abstention-train-{seed}-{arm}.json"
            data=read(path)
            assert (data["seed"],data["objective"],data["protocol"],data["fit_fixture_sha256"])==(
                seed,arm,PROTOCOL,fit_hash)
            assert data["coefficients"]==COEFFICIENTS[arm] and data["aux_weight"]==AUX_WEIGHT
            assert data["fit_widths"]==[4096,8192] and data["steps"]==128
            train=data["history"]
            assert [r["step"] for r in train]==[1,3,8,16,32,64,96,128]
            assert {r["width"] for r in train}=={4096,8192}
            assert data["warm_parameter_sha256"]!=data["parameter_sha256"]
            peers.append(data)
            records[seed,arm]=data
            hashes[path.stem]=digest(path)
            keys[seed,arm]={k:v for k,v in data.items() if k not in ("history","parameter_sha256","peak_bytes")} | {
                "fit_receipt_sha256":digest(path)}
        assert all(all(p[k]==peers[0][k] for k in MATCHED) for p in peers)
        assert len({p["parameter_sha256"] for p in peers})==len(OBJECTIVES)
    return keys, records, hashes


def fit_audit(work):
    manifest=work/"answer-abstention-fit"/"manifest.json"
    _,fit,hashes=receipts(work,manifest)
    for arm in OBJECTIVES:
        path=work/f"answer-abstention-train-{SEEDS[0]}-{arm}-pilot.json"
        pilot=read(path)
        reference=fit[SEEDS[0],arm]
        hashes[path.stem]=digest(path)
        assert all(pilot[k]==reference[k] for k in MATCHED)
        assert pilot["coefficients"]==COEFFICIENTS[arm]
        assert [r["step"] for r in pilot["history"]]==[1,2,3]
        assert {r["width"] for r in pilot["history"]}=={4096,8192}
    values={}
    probe_steps=(32,64,96,128)
    for arm in OBJECTIVES:
        cells=[fit[seed,arm] for seed in SEEDS]
        assert all(row["steps"]==128 and row["training_width"]==4096 for row in cells)
        sec=[row["history"][-1]["seconds"] for row in cells]
        # One 4K LM input and two supervised views, 64 steps at each view width.
        tokens=128*4096+2*64*(4096+8192)
        probes=[[p for p in r["history"] if p["step"] in probe_steps] for r in cells]
        assert all(tuple(q["step"] for q in row)==probe_steps for row in probes)
        values[arm]={"wall_seconds":sec,"input_tokens":tokens,"tokens_per_second":[tokens/s for s in sec],
                     "peak_bytes":[r["peak_bytes"] for r in cells],
                     "mean_probed_training_losses":{key:float(np.mean([[q[key] for q in p] for p in probes]))
                                                     for key in ("answer_ce","abstain_ce","lm","kl")}}
    return {"protocol":PROTOCOL,"fit_fixture_sha256":digest(manifest),"probe_steps":probe_steps,
            "raw_sha256":hashes,"training":values}


def split_policy_receipts(path, policies):
    if path.is_file():
        yield path, None
    else:
        for policy in policies:
            yield path.with_name(f"{path.stem}-{policy}.json"), policy


def summarize_panels(work,manifest,keys,hashes,policies,*,native=False,cross_reader=None):
    spec=read(manifest)
    cases=spec["cases"]
    contexts={NATIVE_WIDTH:CHUNKS} if native else PORTIONS
    expected=[(r["id"],s) for r in cases for s in ("present","missing")]
    family=np.asarray([r["family"] for r in cases])
    if native:
        assert spec["protocol"]==NATIVE and len(cases)==116
        masks={"all":np.ones(116,dtype=bool),"terminal_retained":np.asarray([not r["terminal_missing"] for r in cases])}
    else:
        assert len(cases)==60
        clean=np.asarray([not r["same_witness_elsewhere"] for r in cases])
        assert clean.sum()==36
        masks={"all":np.ones(60,dtype=bool),"clean":clean,"duplicate_witness":~clean}
    results={}
    for width,spans in contexts.items():
        scored={}
        for (seed,arm),fit in keys.items():
            grouped={policy:[] for policy in policies}
            for shard,(start,end) in enumerate(spans):
                path=work/(f"native-generation-eval-{seed}-{arm}-{shard}.json" if native else
                           f"answer-abstention-eval-{seed}-{arm}-{width}-{shard}.json")
                for receipt,policy_hint in split_policy_receipts(path,policies):
                    data=read(receipt)
                    hashes[receipt.stem]=digest(receipt)
                    assert all(data[k]==v for k,v in fit.items() if k!="protocol")
                    assert data["protocol"]==(NATIVE if native else PROTOCOL)
                    assert data.get("split_policy")==policy_hint
                    if native:
                        assert data["fit_protocol"]==PROTOCOL
                    assert (data["test_fixture_sha256"],data["shard"],data["width"],data["decode_cap"],data["batch"])==(
                        digest(manifest),shard,width,24,4)
                    assert set(data["results"])==({policy_hint} if policy_hint else set(ARMS))
                    for policy,row in data["results"].items():
                        if policy not in grouped:
                            continue
                        lines=row["records"]
                        assert [(r["id"],r["status"]) for r in lines]==expected[start:end]
                        assert row["exact_future_mutation_logits"]==513024
                        assert len(row["elapsed_seconds_by_batch"])*4==len(lines)
                        grouped[policy].extend(lines)
            for policy,table in grouped.items():
                assert len(table)==len(expected)
                scored[seed,arm,policy]=metrics(table)
        results[str(width)]={}
        for policy in policies:
            results[str(width)][policy]={}
            for cohort,mask in masks.items():
                values={arm:{k:np.stack([scored[s,arm,policy][k][mask] for s in SEEDS])
                             for k in scored[SEEDS[0],arm,policy]}
                        for arm in OBJECTIVES}
                results[str(width)][policy][cohort]={
                    "size":int(mask.sum()),
                    "metrics":{arm:{k:{"mean":float(v.mean()),"by_seed":v.mean(axis=1).tolist()}
                                    for k,v in row.items()} for arm,row in values.items()},
                    "effects":{comparator:{k:continuous_interval(values[GROUNDED][k]-v,family[mask])
                                           for k,v in values[comparator].items()}
                               for comparator in COMPARATORS},
                }
        if cross_reader is not None:
            assert {"flash", "protected"} <= set(policies)
            cross_reader[str(width)] = {cohort: {arm: {
                key: continuous_interval(np.stack([scored[s, arm, "flash"][key][mask] -
                    scored[s, arm, "protected"][key][mask] for s in SEEDS]), family[mask])
                for key in scored[SEEDS[0], arm, "flash"]}
                for arm in OBJECTIVES} for cohort, mask in masks.items()}
    return results


def language_results(work,keys,hashes):
    spec=work/"transfer-manifest.json"
    books=[r["id"] for r in read(spec)["pg19"]]
    panels={}
    for (seed,arm),fit in keys.items():
        path=work/f"answer-abstention-pg19-{seed}-{arm}.json"
        raw=read(path)
        hashes[path.stem]=digest(path)
        assert all(raw[k]==v for k,v in fit.items())
        assert raw["pg19_fixture_sha256"]==digest(spec)
        assert set(raw["results"])==set(ARMS)
        for mode,panel in raw["results"].items():
            for width,book_rows in panel.items():
                assert [r["id"] for r in book_rows]==books
                panels[seed,arm,mode,width]=np.asarray([r["nll"] for r in book_rows])
    return {w:{policy:{arm:float(np.exp(np.stack([panels[s,arm,policy,w] for s in SEEDS]).mean()))
                       for arm in OBJECTIVES} for policy in ARMS} for w in ("4096","8192")}


def summarize(work,*,native=False,protected_only=False):
    assert native or not protected_only
    policies=("protected",) if protected_only else ARMS
    fixture=work/"answer-abstention-fit"/"manifest.json"
    keys,training,hashes=receipts(work,fixture)
    target=work/("native-generation" if native else "candidate-free-deletion")/"manifest.json"
    fit=read(fixture)
    if native:
        assert read(target)["fit_fixture_sha256"]==digest(fixture)
        assert read(target)["native_manifest_sha256"]==fit["reference_sha256"]["native"]
    else:
        assert fit["reference_sha256"]["exact"]==digest(target)
    reader_effects={} if native and not protected_only else None
    results=summarize_panels(work,target,keys,hashes,policies,native=native,cross_reader=reader_effects)
    primary=results["8192"]["protected"]["all" if native else "clean"]["effects"]
    accepted=all(
        row["pair_correct"]["mean_delta"]>=.05 and row["pair_correct"]["paired_family_bootstrap95_given_seeds"][0]>0.
        and (native or sum(x>0. for x in row["pair_correct"]["by_seed"])>=2)
        for row in primary.values())
    if not native:
        accepted &= primary["answer_only"]["answer_em_present"]["paired_family_bootstrap95_given_seeds"][0]>-.05
    out={"protocol":NATIVE if native else PROTOCOL,"reference_sha256":digest(target),
         "primary_gate":bool(accepted),"results":results,"raw_sha256":hashes}
    if reader_effects is not None:
        out["flash_vs_protected"]=reader_effects
    if not native:
        out["pg19_perplexity"]=language_results(work,keys,hashes)
        out["training_systems"]={f"{s}-{a}":{"seconds":j["history"][-1]["seconds"],"peak_bytes":j["peak_bytes"]}
                                 for (s,a),j in training.items()}
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--protected-only",action="store_true")
    parser.add_argument("--fit-audit",action="store_true")
    argv=parser.parse_args()
    if argv.fit_audit:
        assert not argv.native and not argv.protected_only
        write_json(argv.output,fit_audit(argv.work))
    else:
        write_json(argv.output,summarize(argv.work,native=argv.native,protected_only=argv.protected_only))

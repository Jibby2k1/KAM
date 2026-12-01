#!/usr/bin/env python3
"""Replay matched trained memory heads with and without cached record keys."""

import argparse
import platform
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np
import torch

from audit_kam_natural_data import digest
from fit_kam_revision_memory_heads import ARMS, SEEDS, VIEWS, WIDTH, MemoryHead, load, panel
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-revision-memory-write-cost-v1"
UNMASKED_PROTOCOL = "kam-ld12-revision-memory-write-cost-unmasked-v1"
QUERIES = (1, 4, 16)
REPEATS = 5


def latency(values):
    return {"p50_us": median(values) / 1000,
            "p95_us": quantiles(values,n=20,method="inclusive")[-1] / 1000}


def state(model, q, records, relations, previous, after, arm, unmasked):
    arrived = (after & ~previous).nonzero().flatten()
    assert arrived.numel()==1 and not (previous & ~after).any()
    prior = previous.nonzero().flatten()
    assert prior[0].item()==0
    ids = torch.cat((prior,arrived))
    old = records[prior[1:]]
    new = records[arrived]
    key_old = model.write(old)
    base = torch.cat((model.null[None],key_old))
    cached_energy = -.5*base.square().sum(-1)
    selected_relations = relations[ids][None]
    ones = torch.ones(1,len(ids),dtype=torch.bool)
    raw = model(torch.as_tensor(q[None]),records[None],after[None],relations[None],arm)
    reference = raw[0,ids]

    def predict(keys, energy=None):
        qv = model.project_queries(q[None])
        if energy is None and not unmasked:
            return model.read(qv,keys[None],selected_relations,ones,arm)[0]
        product = (qv*keys).sum(-1)
        if arm=="radial":
            product = product+(-.5*keys.square().sum(-1) if energy is None else energy)
        return product/WIDTH**.5+model.typed_score(selected_relations)[0,:,0]

    def recompute(n):
        t = perf_counter_ns()
        visible = torch.cat((old,new))
        w = perf_counter_ns()
        for _ in range(n):
            keys = torch.cat((model.null[None],model.write(visible)))
            result = predict(keys)
            chosen = result.argmax()
        return result,chosen,w-t,perf_counter_ns()-w

    def project(n):
        t = perf_counter_ns()
        keys = torch.cat((base,model.write(new)))
        w = perf_counter_ns()
        for _ in range(n):
            result = predict(keys)
            chosen = result.argmax()
        return result,chosen,w-t,perf_counter_ns()-w

    def fold(n):
        t = perf_counter_ns()
        written = model.write(new)
        keys = torch.cat((base,written))
        energy = torch.cat((cached_energy,-.5*written.square().sum(-1)))
        w = perf_counter_ns()
        for _ in range(n):
            result = predict(keys,energy)
            chosen = result.argmax()
        return result,chosen,w-t,perf_counter_ns()-w

    modes = {"recompute_keys":recompute,"cache_keys":project}
    if arm=="radial":
        modes["cache_keys_and_energy"] = fold
    for mode, execution in modes.items():
        actual,index,_,_ = execution(1)
        torch.testing.assert_close(actual,reference,atol=2e-5,rtol=2e-5,msg=f"{arm}:{mode} logits")
        assert ids[index].item() == raw[0].argmax().item(), (arm,mode)
    return modes, reference, ids


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":",1)[1].strip()
    return platform.processor() or platform.machine()


@torch.inference_mode()
def benchmark(work, split, encoded, heads, seed, unmasked):
    torch.set_num_threads(1)
    features, encoder = load(split,encoded)
    q, e, m, r, _, ids = panel(split,features,"calibration")
    meta=read(heads/f"revision-memory-{seed}.json")
    assert meta["seed"]==seed and meta["frozen_features_sha256"]==encoder["features_sha256"]
    random = Random(931991+seed)
    observations, model_digests = {}, {}
    for arm in ARMS:
        checkpoint = heads/f"{arm}-{seed}.pt"
        assert digest(checkpoint)==meta["arms"][arm]["checkpoint_sha256"]
        model_digests[arm] = digest(checkpoint)
        model = MemoryHead(features["states"].size(1))
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        model.eval()
        observations[arm] = {}
        for first in range(0,len(ids),len(VIEWS)):
            second = first+1
            assert ids[first][1]=="before" and ids[second]==(ids[first][0],"after")
            assert torch.equal(q[first],q[second]) and torch.equal(e[first],e[second])
            modes, reference, positions = state(model,q[first],e[first],r[second],m[first],m[second],arm,unmasked)
            for n in QUERIES:
                bucket=observations[arm].setdefault(str(n),{})
                for _ in range(REPEATS):
                    for label in random.sample(list(modes),len(modes)):
                        scores, selected, update, read_time = modes[label](n)
                        assert positions[selected].item()==positions[reference.argmax()].item()
                        bucket.setdefault(label,[]).append([update,read_time,update+read_time])
    results = {}
    cases = len(ids)//len(VIEWS)
    draws = np.random.default_rng(38661).integers(cases,size=(10000,cases))
    for arm,buckets in observations.items():
        results[arm]={}
        for n, policies in buckets.items():
            baseline = np.asarray(policies["recompute_keys"])[:,2].reshape(cases,REPEATS)
            result = {}
            for policy, samples in policies.items():
                durations = np.asarray(samples)
                speed = np.median(1-durations[:,2].reshape(cases,REPEATS)/baseline,axis=1)
                result[policy] = {"trials":len(samples),
                    "write":latency(durations[:,0].tolist()),"read_total":latency(durations[:,1].tolist()),
                    "write_and_read":latency(durations[:,2].tolist()),
                    "paired_median_speedup":float(np.median(speed)),
                    "paired95":np.quantile(np.median(speed[draws],axis=1),[.025,.975]).tolist()}
            if unmasked and arm == "radial":
                projected = np.asarray(policies["cache_keys"])[:,2].reshape(cases,REPEATS)
                folded = np.asarray(policies["cache_keys_and_energy"])[:,2].reshape(cases,REPEATS)
                saving = np.median(1-folded/projected,axis=1)
                result["cache_keys_and_energy"]["norm_cache_only_saving"] = float(np.median(saving))
                result["cache_keys_and_energy"]["norm_cache_only_paired95"] = np.quantile(
                    np.median(saving[draws],axis=1),[.025,.975]).tolist()
            results[arm][n]=result
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/f"revision-memory-write-{seed}.json",{
        "protocol":UNMASKED_PROTOCOL if unmasked else PROTOCOL,"seed":seed,"script_sha256":digest(Path(__file__)),"checkpoints":model_digests,
        "encoder_features_sha256":encoder["features_sha256"],"cases":len(ids)//len(VIEWS),
        "replays":REPEATS,"cpu":cpu_name(),"torch_version":str(torch.__version__),
        "results":results,"scope":"one in-memory write plus record selection; frozen encoding and I/O excluded",
        "verified_selected_record_identity_and_reference_logit_tolerance":True,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("work","split","encoded","heads"):
        ap.add_argument(key,type=Path)
    ap.add_argument("--seed",type=int,choices=SEEDS,required=True)
    ap.add_argument("--unmasked",action="store_true")
    a=ap.parse_args()
    benchmark(a.work,a.split,a.encoded,a.heads,a.seed,a.unmasked)

#!/usr/bin/env python3
"""Fit matched record-level dot and radial memories on frozen Llama features."""

import argparse
from copy import deepcopy
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-matched-revision-memory-head-v1"
VIEWS = ("before", "after", "sham", "unknown")
ARMS = ("dot", "radial")
SEEDS = (721311, 721321, 721397)
WIDTH = 48
BATCH = 32
STEPS = 650


def pair_features(row, country, observed, cutoff):
    entity, month, published, arrival, _ = row
    same_entity, same_observation = entity == country, month == observed
    offset = max(-2., min(2., (month-observed)/12))
    age = min(2., max(0., (cutoff-published)/365.25))
    delay = max(-2., min(2., (arrival-published)/365.25))
    return (same_entity, same_observation, same_entity and same_observation,
            offset, abs(offset), age, delay, 0.)


def panel(split, archive, partition):
    manifest = read(split/"revision-update-training-manifest.json")["partitions"][partition]
    source, answers = split/f"{partition}-inputs.json", split/f"{partition}-oracle.json"
    assert digest(source)==manifest["inputs_sha256"] and digest(answers)==manifest["oracle_sha256"]
    cases, labels = read(source), read(answers)
    assert len(cases)==len(labels)==manifest["pairs"]
    feature_bank = archive["states"]
    reference = archive["references"][partition]
    n = 1+max(len(r["memory_events"]) for r in cases)
    queries, candidates, legal, relation, targets, keys = [], [], [], [], [], []
    for case, oracle in zip(cases,labels,strict=True):
        cid = case["id"]
        assert cid==oracle["id"] and cid in reference
        lookup = reference[cid]
        q = feature_bank[lookup["query"]]
        rows = case["memory_events"]
        assert len(rows)==len(lookup["events"])
        index = torch.tensor(lookup["events"],dtype=torch.long)
        buf = torch.zeros(n,q.numel())
        buf[1:1+len(rows)] = feature_bank[index]
        country = case["country"]
        y,m = map(int,case["observation"].split("-"))
        observed = y*12+m-1
        cutoff = case["publication_and_knowledge_cutoff"]
        for view in VIEWS:
            edits = dict(case["arrival_edits"]["before" if view=="unknown" else view])
            feat = torch.zeros(n,8)
            feat[0,-1] = 1.
            mask = torch.zeros(n,dtype=torch.bool)
            mask[0] = True
            gold = [(0,0)]
            for i,row in enumerate(rows,1):
                entity,month,published,default_arrival,value = row
                arrival = edits.get(i-1,default_arrival)
                same = (entity,month)==(country,observed)
                if max(published,arrival) > cutoff or (view=="unknown" and same):
                    continue
                mask[i] = True
                feat[i] = torch.as_tensor(pair_features((entity,month,published,arrival,value),
                                                        country,observed,cutoff))
                if same:
                    gold.append((published,i))
            selected = max(gold)[1]
            assert (selected==0)==(view=="unknown")
            if selected:
                assert rows[selected-1][-1]==oracle["answers"][view]
            queries.append(q)
            candidates.append(buf)
            legal.append(mask)
            relation.append(feat)
            targets.append(selected)
            keys.append((cid,view))
    return (torch.stack(queries),torch.stack(candidates),torch.stack(legal),
            torch.stack(relation),torch.as_tensor(targets,dtype=torch.long),keys)


class MemoryHead(nn.Module):
    def __init__(self, coordinates):
        super().__init__()
        self.q = nn.Linear(coordinates,WIDTH)
        self.k = nn.Linear(coordinates,WIDTH)
        self.null = nn.Parameter(torch.zeros(WIDTH))
        self.typed_score = nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,1))
        self.feature_scale = coordinates**0.5

    def project_queries(self, vectors):
        return F.silu(self.q(vectors*self.feature_scale))

    def write(self, vectors):
        return F.silu(self.k(vectors*self.feature_scale))

    def read(self, q, k, relations, mask, architecture):
        dtype = q.dtype
        energy = (q[:,None]*k).sum(-1)
        if architecture=="radial":
            energy = energy-.5*k.square().sum(-1)
        logits = energy/WIDTH**.5+self.typed_score(relations).squeeze(-1)
        return logits.to(dtype).masked_fill(~mask,-torch.inf)

    def forward(self, queries, records, mask, relations, architecture):
        q = self.project_queries(queries)
        k = torch.cat((self.null[None,None].expand(len(queries),1,-1),
                       self.write(records[:,1:])),dim=1)
        return self.read(q,k,relations,mask,architecture)


@torch.inference_mode()
def fixture(model, data, architecture):
    q,e,m,typed,_,_ = data
    q,e,m,typed = (x[:8] for x in (q,e,m,typed))
    forward = model(q,e,m,typed,architecture)
    # A record whose event is not visible can never modify the read.
    changed = torch.where(m[...,None],e,100*torch.ones_like(e))
    assert torch.equal(forward,model(q,changed,m,typed,architecture))
    qv = model.project_queries(q)
    kv = torch.cat((model.null[None,None].expand(len(q),1,-1),model.write(e[:,1:])),dim=1)
    for i in range(len(q)):
        visible = m[i].nonzero().flatten()
        # Install only the records the stream admits. Include the shared null prototype.
        replay_keys = model.write(e[i,visible[1:]])
        selected_keys = torch.cat((model.null[None],replay_keys),dim=0)[None]
        replay_mask = torch.ones(1,len(visible),dtype=torch.bool)
        result = model.read(qv[i:i+1],selected_keys,typed[i,visible][None],replay_mask,architecture)
        torch.testing.assert_close(forward[i,visible],result[0],atol=1e-5,rtol=1e-5)
    raw = -.5*(qv[:,None]-kv).square().sum(-1)
    centered = (qv[:,None]*kv).sum(-1)-.5*kv.square().sum(-1)-.5*qv.square().sum(-1)[:,None]
    torch.testing.assert_close(raw,centered,atol=1e-5,rtol=1e-5)


@torch.inference_mode()
def evaluate(model, data, architecture):
    q,e,mask,rel,target,ids = data
    out = model(q,e,mask,rel,architecture)
    chosen = out.argmax(-1)
    indexed = torch.arange(e.size(1)-1,-1,-1)
    # This reversal includes the null key and is applied after writing, at query time.
    perm = out.index_select(1,indexed)
    reordered = indexed[perm.argmax(-1)]
    max_margin = (out.topk(2,dim=-1).values[:,0]-out.topk(2,dim=-1).values[:,1]).min().item()
    assert torch.equal(chosen,reordered) or max_margin==0
    correct = chosen==target
    rows = [{"id":cid,"view":view,"correct":bool(ok),"selected_index":int(tag),
             "target_index":int(gold)} for (cid,view),ok,tag,gold in zip(ids,correct,chosen,target,strict=True)]
    losses = F.cross_entropy(out,target,reduction="none")
    all_correct = correct.view(-1,len(VIEWS))
    return {"nll":losses.mean().item(),"accuracy":correct.float().mean().item(),
            "joint_before_after":all_correct[:,:2].all(-1).float().mean().item(),
            "joint_before_after_sham":all_correct[:,:3].all(-1).float().mean().item(),
            "view_accuracy":dict(zip(VIEWS,all_correct.float().mean(0).tolist(),strict=True)),
            "rows":rows,"same_selection_under_reversal":int((chosen==reordered).sum()),
            "minimum_selection_margin":max_margin}


def load(split, encoded):
    manifest = encoded/"revision-encoder-manifest.json"
    receipt = read(encoded/"revision-encoder-receipt.json")
    assert receipt["manifest_sha256"]==digest(manifest)
    assert read(manifest)["split_manifest_sha256"]==digest(split/"revision-update-training-manifest.json")
    feature = encoded/"revision-encoder-features.pt"
    assert digest(feature)==receipt["features_sha256"]
    x = torch.load(feature,map_location="cpu",weights_only=True)
    assert x["manifest_sha256"]==digest(manifest) and x["states"].ndim==2
    return x,receipt


def run(work, split, encoded, seed):
    torch.set_num_threads(1)
    archive, encoded_receipt = load(split,encoded)
    training = panel(split,archive,"fit")
    calibration = panel(split,archive,"calibration")
    torch.manual_seed(seed)
    reference = MemoryHead(archive["states"].size(1))
    sampler = torch.Generator().manual_seed(seed+1909)
    batches = torch.randint(0,len(training[-1]),(STEPS,BATCH),generator=sampler)
    work.mkdir(parents=True,exist_ok=True)
    outcome = {}
    for arm in ARMS:
        model = deepcopy(reference)
        opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.002)
        loss_history = []
        fixture(model,calibration,arm)
        start = perf_counter()
        for step,index in enumerate(batches,1):
            q,e,m,r,targets = (arr[index] for arr in training[:-1])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(q,e,m,r,arm),targets)
            loss.backward()
            opt.step()
            if step%50==0 or step==1:
                loss_history.append([step,loss.item()])
        wall = perf_counter()-start
        fixture(model,calibration,arm)
        snapshot = work/f"{arm}-{seed}.pt"
        temp = snapshot.with_suffix(".pending")
        torch.save(model.state_dict(),temp)
        temp.replace(snapshot)
        outcomes = evaluate(model,calibration,arm)
        outcome[arm] = outcomes | {"training_seconds":wall,"sample_losses":loss_history,
                                   "parameters":sum(p.numel() for p in model.parameters()),
                                   "checkpoint_sha256":digest(snapshot)}
    assert len({d["parameters"] for d in outcome.values()})==1
    write_json(work/f"revision-memory-{seed}.json",{"protocol":PROTOCOL,"seed":seed,
        "script_sha256":digest(Path(__file__)),"split_manifest_sha256":digest(split/"revision-update-training-manifest.json"),
        "frozen_features_sha256":encoded_receipt["features_sha256"],"features_model":encoded_receipt["model"],
        "calibration_only":True,"sampler_sha256":sha256(batches.numpy().tobytes()).hexdigest(),
        "steps":STEPS,"batch":BATCH,"arms":outcome,"future_mask_and_radial_control_passed":True})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("work","split","encoded"):
        ap.add_argument(field,type=Path)
    ap.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a = ap.parse_args()
    run(a.work,a.split,a.encoded,a.seed)

#!/usr/bin/env python3
"""Trace relative bridge scores, global routing cutoff, and exact selected blocks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from audit_kam_natural_data import stable, words
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import digest
from kam_backbone_block_attention import BLOCK, BUDGET, block_attention
from kam_direct_route_supervision import LAYERS, RUNS, load_updated
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_query_routing_fit import CUES, PROTOCOL as PARENT, template
from probe_kam_route_gradients import final_tile_proxy

PROTOCOL = "kam-question-route-score-frontier-v1"
PANELS = ("fit-4k", "native-original-8k", "native-near-8k", "native-near-4k", "2wiki-8k")
METRICS = ("logmean_margin", "relative_correct", "two_group_loss", "cutoff_margin",
           "reconstructed_correct", "selected_margin", "gold_hit", "rival_hit", "flex_set_parity")


def transport(cases, frames, width):
    assert width in (4096,8192)
    result, designs = [], []
    for case, rows in zip(cases,frames,strict=True):
        n = case["slot_width"]
        a,b = case["site_tokens"]
        h = int(stable(f"{PROTOCOL}:{case['id']}")[:16],16)
        pa,pb = (7+h%11)*BLOCK, (29+(h//11)%14)*BLOCK
        assert 384 <= pa < pa+n < pb < pb+n <= 3072
        assert 0 < a < a+n < b < b+n < case["earliest_query_change"]
        targets = [[[(old*BLOCK-lo+new)//BLOCK for old in group]
                    for lo,new,group in zip((a,b),(pa,pb),orientation,strict=True)]
                   for orientation in case["block_targets"]]
        deck = {}
        for key, _, _ in CUES:
            item = rows[key]
            x = item["ids"]
            assert len(x)==8192
            stack = x[:a] + x[a+n:b] + x[b+n:]
            stack[pa:pa] = x[a:a+n]
            stack[pb:pb] = x[b:b+n]
            assert Counter(stack)==Counter(x) and stack[:384]==x[:384] and stack[-1024:]==x[-1024:]
            assert stack[pa:pa+n]==x[a:a+n] and stack[pb:pb+n]==x[b:b+n]
            if width==4096:
                stack = stack[:3072] + stack[7168:]
            assert len(stack)==width
            deck[key] = {**item,"ids":stack}
        for orientation in (0,1):
            assert deck[f"{orientation}0"]["ids"][:-1024]==deck[f"{orientation}1"]["ids"][:-1024]
        earliest = case["earliest_query_change"] - (8192-width)
        result.append(deck)
        designs.append({**case,"site_tokens":[pa,pb],"block_targets":targets,"earliest_query_change":earliest})
    return designs,result


def terms(text):
    return {word for word in words(text) if len(word)>2}


def lexical(tokenizer, cases, samples):
    _, before, after = template(tokenizer)
    rows = {}
    for case, prompts in zip(cases,samples,strict=True):
        n = case["slot_width"]
        stats = {}
        for key,orientation,query in CUES:
            tokens = prompts[key]["ids"]
            assert tokens[-len(after):] == after
            end = len(tokens)-len(after)
            cuts = [i for i in range(end-512,end-len(before)) if tokens[i:i+len(before)]==before]
            assert len(cuts)==1
            q = terms(tokenizer.decode(tokens[cuts[0]+len(before):end]))
            assert q
            passages = [terms(tokenizer.decode(tokens[start:start+n])) for start in case["site_tokens"]]
            scores = [len(q & p) / len(q) for p in passages]
            gold = orientation ^ query
            stats[key] = scores[gold] - scores[1-gold]
        rows[case["id"]] = stats
    return rows


class FrontierAttention(WindowAttention):
    def forward(self,module,q,k,v,mask,dropout=0.0,scaling=None,**kwargs):
        if module.layer_idx not in LAYERS:
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)
        assert self.mode=="protected" and mask is None and not dropout and module.is_causal
        out,route = block_attention(q,k,v,scaling,keep_first=True,record_routes=True)
        selected = route[0,:,-1,:].long()
        logits = final_tile_proxy(q,k)[0]
        gold, rival = self.targets
        assert gold.min()>0 and rival.min()>0 and gold.max()<=logits.size(1) and rival.max()<=logits.size(1)
        scores = [logits.index_select(-1,x-1) for x in (gold,rival)]
        g,a = (group.logsumexp(-1)-math.log(group.size(-1)) for group in scores)
        group_gap = g-a
        # Current, previous, and first are mandatory. The other five slots
        # contain the best five nonzero older blocks.
        count = BUDGET-3
        others = logits.clone()
        others[:,gold-1] = -torch.inf
        cutoff = others.topk(count,dim=-1).values[:,-1]
        cut_gap = scores[0].amax(-1)-cutoff
        reconstructed = logits.argsort(dim=-1,descending=True,stable=True)[:,:count]+1
        actual_flex = selected[:,2:].sort(-1).values[:,1:]
        g_hit,r_hit = [(selected[:,:,None]==group).any(dim=(1,2)) for group in (gold,rival)]
        reconstructed_hit = (reconstructed[:,:,None]==gold).any(dim=(1,2))
        public = torch.stack((group_gap, (group_gap>0).float()+.5*(group_gap==0),
                             torch.nn.functional.softplus(-group_gap), cut_gap, reconstructed_hit.float(),
                             g_hit.float()-r_hit.float(), g_hit.float(), r_hit.float(),
                             (actual_flex==reconstructed.sort(-1).values).all(dim=-1).float())).mean(-1)
        assert torch.isfinite(public).all()
        self.rows[module.layer_idx] = dict(zip(METRICS,public.tolist(),strict=True))
        self.hits[module.layer_idx] = {name: int(hit.sum()) for name,hit in
            (("site_a",g_hit if self.gold_site==0 else r_hit),("site_b",r_hit if self.gold_site==0 else g_hit),
             ("both",g_hit & r_hit))} | {"heads":g_hit.numel()}
        return out,None


def read_panel(manifest,inputs):
    spec = read(manifest)
    assert spec["protocol"]==PARENT and spec["input_sha256"]==digest(inputs)
    return spec["pairs"],read(inputs)


def collect_panels(root,work):
    tokenizer,tokpath = load_locked_tokenizer(root)
    question = work/"question-route-fit"
    confirmer = work/"question-route-2wiki"
    files = (question/"train-manifest.json", question/"native-manifest.json", confirmer/"manifest.json")
    assert all(read(path)["tokenizer_sha256"]==digest(tokpath) for path in files)
    train = read_panel(files[0],question/"train-inputs.json")
    native = read_panel(files[1],question/"native-inputs.json")
    extra = read_panel(files[2],confirmer/"inputs.json")
    panels = dict(zip(PANELS,(train,native,transport(*native,8192),transport(*native,4096),extra),strict=True))
    return tokenizer,files,panels


@torch.inference_mode()
def run(root,source,work,index):
    assert torch.cuda.get_device_name()==GPU
    name, keys, checkpoint, model, stack, projection, attention = load_updated(
        root,source,work,index,FrontierAttention,position_train=True,question_route=True)
    tok, files, panels = collect_panels(root,work)
    original = work/f"question-route-eval-{name}.json"
    old = read(original)
    assert old["checkpoint_sha256"]==checkpoint and old["fixture_sha256"]==digest(files[1])
    outcomes = {}
    attention.mode="protected"
    with attention.installed():
        for label,(cases,frames) in panels.items():
            comparison = lexical(tok,cases,frames)
            panel = []
            for j,(case,views) in enumerate(zip(cases,frames,strict=True)):
                variants = {}
                for tag,orientation,query in CUES:
                    item = views[tag]
                    assert item["id"]==case["id"] and stable(item["question"])==case["question_sha256"][query]
                    ids = torch.tensor([item["ids"]],device="cuda")
                    gold = orientation ^ query
                    attention.targets = [torch.tensor(case["block_targets"][orientation][i],device="cuda")
                                         for i in (gold,1-gold)]
                    attention.gold_site = gold
                    attention.rows,attention.hits = {},{}
                    next_logits(model,stack,ids,torch.ones_like(ids,dtype=torch.bool),projection=projection)
                    assert set(attention.rows)==set(LAYERS)
                    if label=="native-original-8k":
                        recorded = old["route_outcomes"][tag][j]
                        assert recorded["id"]==case["id"] and all(recorded["hits"][str(layer)]==attention.hits[layer]
                                                                for layer in LAYERS)
                    variants[tag]=attention.rows
                panel.append({"id":case["id"],"variants":variants,"lexical":comparison[case["id"]]})
            private_hash = sha256(json.dumps(frames,separators=(",",":"),sort_keys=True).encode()).hexdigest()
            outcomes[label] = {"cases":[{k:c[k] for k in ("id","families","linked","site_tokens")} for c in cases],
                               "derived_frames_sha256":private_hash,"rows":panel}
    write_json(work/f"question-route-frontier-{name}.json",keys | {"protocol":PROTOCOL,
        "adapter_sha256":checkpoint,"parent_shas":[digest(f) for f in files],
        "original_route_sha256":digest(original),"outcomes":outcomes})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        p.add_argument(key,type=Path)
    p.add_argument("index",type=int,choices=range(len(RUNS)))
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if a.audit:
        tokenizer,files,panels=collect_panels(a.root,a.work)
        counts={label:len(lexical(tokenizer,*data)) for label,data in panels.items()}
        assert tuple(counts.values())==(64,32,32,32,20)
        write_json(a.work/"question-route-frontier-input-audit.json",{"protocol":PROTOCOL,"counts":counts,
                                    "parent_shas":[digest(p) for p in files],"passed":True})
        print("Question-route candidate transport and score-frontier input validation passed.",flush=True)
    else:
        run(a.root,a.source,a.work,a.index)

#!/usr/bin/env python3
"""Measure cache-free short answer generation on exact MuSiQue support deletion pairs."""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from eval_kam_evidence_loss_extensions import ARMS, RUNS, load_checkpoint
from kam_adapter_preservation import digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import answer_metrics
from kam_pretrained_adapters import mixed_precision
from prepare_kam_candidate_free_deletion import COMPACT_WIDTH, DECODE_CAP, PROTOCOL, WIDTHS
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer

BATCH = 4
ABSTENTION = ("insufficient", "insufficient evidence", "insufficient information",
              "not enough evidence", "not enough information")


def project(model, tokens, mask, positions, index):
    with mixed_precision():
        hidden = model.model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                             use_cache=False).last_hidden_state
        return model.lm_head(hidden[:, index:index+1])[:, 0].float()


def causal_audit(model, tokens, mask, positions, prompt_len):
    before = project(model,tokens,mask,positions,prompt_len-1)
    changed = tokens.clone()
    changed[:, prompt_len:] = torch.arange(37,37+DECODE_CAP,device=tokens.device)
    after = project(model,changed,mask,positions,prompt_len-1)
    assert before.shape[0] == BATCH and torch.isfinite(before).all()
    assert torch.equal(before,after), ("future-token mutation changed vocabulary logits",
                                       int((before!=after).sum()),float((before-after).abs().max()))
    return before.numel()


def generate(model, tokens, mask, positions, stop, prompt_len):
    done = torch.zeros(tokens.size(0),device=tokens.device,dtype=torch.bool)
    eos = torch.zeros_like(done)
    counts = torch.zeros_like(done,dtype=torch.long)
    for step in range(DECODE_CAP):
        slot = prompt_len+step
        choice = project(model,tokens,mask,positions,slot-1).argmax(-1)
        active = ~done
        hit = (choice.unsqueeze(1)==stop).any(dim=1) & active
        eos |= hit
        counts += active & ~hit
        tokens[:,slot] = torch.where(active,choice,0)
        done |= hit
        if bool(done.all()):
            break
    return tokens[:,prompt_len:].tolist(),counts.tolist(),eos.tolist()


def evaluate(model,stack,attention,tokenizer,samples,mode,width):
    attention.mode=mode
    prompt_len = width-DECODE_CAP
    mask = torch.ones((BATCH,width),device="cuda",dtype=torch.bool)
    pos = torch.arange(width,device="cuda").unsqueeze(0).expand(BATCH,-1).contiguous()
    stop = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
    assert tokenizer.convert_tokens_to_ids("<|eot_id|>") in stop
    records = []
    checked = 0
    timings = []
    stack.context(mask,False)
    for begin in range(0,len(samples),BATCH):
        rows = samples[begin:begin+BATCH]
        assert len(rows) == BATCH and all(len(r["ids"])==prompt_len for r in rows)
        tokens = torch.zeros((BATCH,width),device="cuda",dtype=torch.long)
        tokens[:, :prompt_len] = torch.tensor([r["ids"] for r in rows],device="cuda")
        if begin == 0:
            checked = causal_audit(model,tokens,mask,pos,prompt_len)
        torch.cuda.synchronize()
        start = perf_counter()
        predicted,counts,eos = generate(model,tokens,mask,pos,stop,prompt_len)
        torch.cuda.synchronize()
        timings.append(perf_counter()-start)
        for row,seq,n,stopped in zip(rows,predicted,counts,eos,strict=True):
            text = tokenizer.decode(seq[:n],skip_special_tokens=True).strip()
            words = text.casefold().strip(".!? \t\n\r")
            em,f1 = answer_metrics(text,row["answers"])
            records.append({"id":row["id"],"status":row["status"],"answer_em":em,"answer_f1":f1,
                            "abstain_exact":words==ABSTENTION[0],"abstain_relaxed":words in ABSTENTION,
                            "generated_tokens":n,"eos":stopped,"cap":not stopped})
    return {"records":records,"elapsed_seconds_by_batch":timings,"exact_future_mutation_logits":checked}


@torch.inference_mode()
def run(root,source,work,index,width,pilot,shard=None):
    assert shard is None or (width==8192 and not pilot and 0<=shard<3)
    assert torch.cuda.get_device_name()==GPU
    compact = width==COMPACT_WIDTH
    assert not compact or not pilot
    folder = work/("candidate-free-deletion-compact" if compact else "candidate-free-deletion")
    manifest = folder/"manifest.json"
    spec = read(manifest)
    tokenizer,tokenfile = load_locked_tokenizer(root)
    assert spec["protocol"]==PROTOCOL and spec["tokenizer_sha256"]==digest(tokenfile)
    assert spec["decode_cap"]==DECODE_CAP and spec["widths"]==([COMPACT_WIDTH] if compact else list(WIDTHS))
    name,info,model,stack,_,attention = load_checkpoint(root,source,work,index)
    results = {}
    for length in (WIDTHS if pilot else (width,)):
        path = folder/f"tokens-{length}.json"
        assert digest(path)==spec["input_sha256"][str(length)]
        samples = read(path)
        assert [(r["id"],r["status"]) for r in samples]==[(q["id"],s) for q in spec["cases"] for s in ("present","missing")]
        if shard is not None:
            assert len(samples)==120
            samples=samples[40*shard:40*(shard+1)]
        with attention.installed():
            results[str(length)] = {mode:evaluate(model,stack,attention,tokenizer,samples[:8] if pilot else samples,mode,length)
                                    for mode in ARMS}
    suffix = "pilot" if pilot else f"{name}-{width}"
    if shard is not None:
        suffix += f"-chunk-{shard}"
    write_json(work/f"candidate-free-deletion-{suffix}.json",info | {"protocol":PROTOCOL,
        "fixture_sha256":digest(manifest),"decode_cap":DECODE_CAP,"batch":BATCH,"results":results}
        | ({"shard":[shard,3]} if shard is not None else {}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","source","work"):
        p.add_argument(n,type=Path)
    p.add_argument("index",type=int,choices=range(len(RUNS)))
    p.add_argument("width",type=int,choices=(COMPACT_WIDTH,*WIDTHS))
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--shard",type=int,choices=range(3))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index,a.width,a.pilot,a.shard)

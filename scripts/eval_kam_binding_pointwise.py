#!/usr/bin/env python3
"""Compare independent candidate support scores with pooled mirrored A/B."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from audit_kam_natural_data import digest
from eval_kam_binding_language_shift import CONDITIONS, CORPORA
from eval_kam_binding_prompt_layout import blocks, PROTOCOL as LAYOUT
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import GPU, read

PROTOCOL = "kam-binding-pointwise-v1"
COMPARISONS = {"point-title": "titles-only", "point-passage": "body-first"}
BATCH = 16


def prepare(records, tokenizer):
    arms = (*COMPARISONS, *COMPARISONS.values())
    tokens, gold = {arm: [] for arm in arms}, []

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def chat(text):
        return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)

    marker = "KAM_CONTENT_BLOCKS"
    reference_task = ("Select the candidate that the request refers to. Use the assignment note and candidate titles. "
                      "Reply with A or B." + marker + "\n\nChoice:")
    scaffold = tuple(encode(x) for x in chat(reference_task).split(marker))
    point_task = "Decide whether the candidate is the one that the request refers to. Use the assignment note. Reply with Yes or No."
    for row in records:
        for condition in CONDITIONS:
            for view in row["surface"][condition]:
                gold.append(view["gold"])
                for i, candidate in enumerate(row["keys"]):
                    ref = blocks(tokenizer, scaffold, row, view, i)
                    for arm in COMPARISONS.values():
                        tokens[arm].append(ref[arm])
                    for variant, field in (("point-title", "name"), ("point-passage", "passage")):
                        query = f"{point_task}\n\n{view['query']}\n\nCandidate:\n{candidate[field]}\n\nChoice:"
                        tokens[variant].append(encode(chat(query)))
    assert len(gold)*2 == len(tokens["point-title"])
    return tokens, gold


def run(work, model_root, corpus):
    import torch
    from eval_kam_pretrained import pad
    from kam_adapter_preservation import load_registered_model, model_identity

    manifest = work/"layout-manifest.json"
    metadata = read(manifest)
    assert metadata["protocol"] == LAYOUT and tuple(metadata["conditions"]) == CONDITIONS
    fixture = work/f"layout-{corpus}.json"
    panel = metadata["panels"][corpus]
    assert digest(fixture) == panel["fixture_sha256"] and torch.cuda.get_device_name() == GPU
    records = read(fixture)
    assert [row["id"] for row in records] == panel["group_ids"]
    model, tokenizer = load_registered_model(model_root)
    prompts, gold = prepare(records, tokenizer)
    options = {branch: [tokenizer.encode(name, add_special_tokens=False) for name in labels]
               for branch, labels in (("point", ("No", "Yes")), ("pair", ("A", "B")))}
    assert all(len(value)==1 for codes in options.values() for value in codes)
    ids = {mode: [value[0] for value in codes] for mode,codes in options.items()}

    @torch.inference_mode()
    def score(rows,arm):
        token, mask = pad(rows, tokenizer.pad_token_id)
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        state = model.model(input_ids=token, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
        logits = model.lm_head(state[:, -1])[:,ids["point" if arm in COMPARISONS else "pair"]].float()
        return logits[:,1] - logits[:,0]

    assert len(gold)*2 % BATCH == 0
    results = {arm: [None]*len(gold) for arm in prompts}
    baselines = {ref: [None]*(len(gold)*2) for ref in COMPARISONS.values()}
    timings = []
    grouped = sorted(range(len(gold)//4), key=lambda i:(max(map(len,prompts["body-first"][8*i:8*i+8])),i))
    arms = tuple(prompts)
    for arm in arms:
        score(prompts[arm][:BATCH],arm)
    for start in range(0,len(grouped),BATCH//8):
        views = [j for i in grouped[start:start+BATCH//8] for j in range(4*i,4*i+4)]
        matched = [p for view in views for p in (2*view,2*view+1)]
        cut = start//(BATCH//8) % len(arms)
        times = {}
        for arm in arms[cut:]+arms[:cut]:
            chosen = [prompts[arm][i] for i in matched]
            torch.cuda.synchronize()
            before = perf_counter()
            margins = score(chosen,arm).reshape(-1,2)
            torch.cuda.synchronize()
            times[arm] = (perf_counter()-before)*1000
            assert torch.isfinite(margins).all()
            if arm in COMPARISONS:
                # A positive candidate-0 advantage is a negative B-minus-A margin.
                advantage = margins[:,1]-margins[:,0]
                assert torch.equal(margins[:,0]-margins[:,1], -advantage)
            else:
                advantage = (margins[:,0]-margins[:,1])*.5
                for i,value in zip(matched,margins.flatten().tolist(),strict=True):
                    baselines[arm][i] = value * (2*(gold[i//2]^(i%2))-1)
            for i,value in zip(views,advantage.tolist(),strict=True):
                results[arm][i] = value * (2*gold[i]-1)
        timings.append(times)
    write_json(work/f"pointwise-{corpus}.json",
               {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"source_sha256":digest(Path(__file__)),
                "model":model_identity(model_root)[:2],"gpu":GPU,"results":results,"pair_baselines":baselines,
                "median_tokens":{arm:median(map(len,rows)) for arm,rows in prompts.items()},"timings_ms":timings})


def summary(work):
    import numpy as np

    path = work/"layout-manifest.json"
    meta = read(path)
    scores, raw = {}, {}
    rng = np.random.default_rng(419420)
    for corpus in CORPORA:
        file = work/f"pointwise-{corpus}.json"
        current = read(file)
        assert current["protocol"] == PROTOCOL and current["manifest_sha256"] == digest(path)
        assert current["source_sha256"] == digest(Path(__file__))
        raw[file.stem] = digest(file)
        count = len(meta["panels"][corpus]["group_ids"])
        draws = rng.integers(0,count,(10000,count))
        results = {arm: np.asarray(value).reshape(count,len(CONDITIONS),4) for arm,value in current["results"].items()}
        whole = {arm: (x>0).all(axis=-1) for arm,x in results.items()}
        for baseline,data in current["pair_baselines"].items():
            assert np.array_equal(np.asarray(data).reshape(count,len(CONDITIONS),4,2).mean(axis=-1),results[baseline])
        differences = {}
        for arm,ref in COMPARISONS.items():
            d = whole[arm].astype(float).mean(axis=1) - whole[ref].mean(axis=1)
            interval = np.quantile(d[draws].mean(axis=1),(.025,.975)).tolist()
            reduction = median(1-t[arm]/t[ref] for t in current["timings_ms"])
            differences[arm] = {"vs":ref,"quartet_gap":float(d.mean()),"paired95":interval,
                                "paired_median_time_reduction":reduction,
                                "meets_registered_gates": bool(d.mean()>=-.02 and interval[0]>-.05 and reduction>=.05)}
        scores[corpus] = {"groups":count,"model":current["model"],"gpu":current["gpu"],"arms":{
             arm:{"quartet":dict(zip(CONDITIONS,whole[arm].mean(axis=0).tolist(),strict=True)),
                  "view":dict(zip(CONDITIONS,(x>0).mean(axis=(0,2)).tolist(),strict=True)),
                  "ties":int((x==0).sum()),"median_tokens":current["median_tokens"][arm],
                  "batch_p50_ms":median(t[arm] for t in current["timings_ms"])} for arm,x in results.items()},
             "contrasts":differences}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(path),"raw_sha256":raw,"corpora":scores}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    command=cli.add_subparsers(dest="mode",required=True)
    infer=command.add_parser("run")
    infer.add_argument("work",type=Path)
    infer.add_argument("model",type=Path)
    infer.add_argument("corpus",choices=CORPORA)
    agg=command.add_parser("summary")
    agg.add_argument("work",type=Path)
    agg.add_argument("output",type=Path)
    cfg=cli.parse_args()
    if cfg.mode=="run":
        run(cfg.work,cfg.model,cfg.corpus)
    else:
        write_json(cfg.output,summary(cfg.work))

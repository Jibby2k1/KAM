#!/usr/bin/env python3
"""Compare exact token-block permutations on fresh evidence-binding quartets."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from audit_kam_natural_data import digest, stable
from augment_kam_evidence_binding import known_bindings, prior_text
from eval_kam_binding_contextual_control import checked_rows, LIMIT
from eval_kam_binding_language_shift import CONDITIONS, CORPORA, surfaces
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_binding import WIDTH, dataset, endpoint, normal, reserve_musique_titles, title_aliases
from run_kam_evidence_binding import GPU, fixture, read

PROTOCOL = "kam-binding-prompt-layout-v1"
TARGET = 192
ORDERS = {"body-last": ("task", "roster", "body"),
          "body-first": ("body", "task", "roster"),
          "roster-last": ("task", "body", "roster"),
          "task-last": ("roster", "body", "task"),
          "titles-only": ("task", "roster")}
MAJOR = (("body-first", "body-last"), ("body-first", "titles-only"))


def freeze(args):
    from tokenizers import Tokenizer

    anchor = args.binding / "frozen" / "binding-manifest.json"
    original = read(anchor)
    previous = args.language / "language-manifest.json"
    assert original["supplement"]["new_reservations_sha256"] == digest(args.reserved)
    assert original["pilot_sha256"] == digest(args.pilot) and original["source_musique"] == digest(args.musique)
    assert original["source_hotpotqa"] == {"train": [digest(p) for p in args.hotpot],
                                          "dev": [digest(p) for p in args.hotpot_dev]}
    assert original["supplement"]["twowiki_source"]["sha256"] == digest(args.twowiki)
    assert original["encoder"]["files"]["tokenizer.json"] == digest(args.tokenizer)
    assert read(previous)["parent_manifest_sha256"] == digest(anchor)
    codec = Tokenizer.from_file(str(args.tokenizer))
    old_rows = [fixture(args.binding, original, name) for name in original["panels"]]
    old_rows += [checked_rows(args.language, corpus, codec)[1] for corpus in CORPORA]
    older_ids = {key["id"] for rows in old_rows for row in rows if "keys" in row for key in row["keys"]}
    excluded = set(args.reserved.read_text().split()) | older_ids
    used = set().union(*(known_bindings(rows) for rows in old_rows), reserve_musique_titles(args.musique, excluded),
                       prior_text([*args.hotpot, *args.hotpot_dev, args.twowiki], excluded))
    for case in read(args.pilot)["pilot_reservations"]:
        used.update({case["id"], *title_aliases(case["endpoint_title"])})
    args.output.mkdir(parents=True, exist_ok=True)
    panels = {}
    for corpus in CORPORA:
        source, allowed = (args.hotpot, ("bridge",)) if corpus == "hotpot" else ([args.twowiki], ("compositional",))
        pool = []
        for row in dataset(source):
            if row["id"] in excluded:
                continue
            names = set().union(*(title_aliases(t) for t in row["supporting_facts"]["title"]))
            if used & names:
                continue
            key = endpoint(row, codec, allowed)
            if key is None:
                continue
            identities = {key["id"], normal(key["question"]), *names}
            if not used & identities:
                pool.append((stable(PROTOCOL+key["id"]), key, identities))
        pool.sort(key=lambda member: member[0])
        new, ids = [], set()
        for index, (_order, a, left) in enumerate(pool):
            if used & left:
                continue
            for _other, b, right in pool[index+1:index+101]:
                if used & right or left & right:
                    continue
                case = surfaces(codec, (a,b))
                if case is not None:
                    new.append(case)
                    used.update(left | right)
                    ids.update({a["id"], b["id"]})
                    break
            if len(new) == TARGET:
                break
        assert len(new) == TARGET and len(ids) == 2*TARGET and not ids & excluded, (corpus,len(new),len(pool))
        name = f"layout-{corpus}.json"
        show = args.output / name
        write_json(show,new)
        panels[corpus] = {"group_ids":[r["id"] for r in new],"question_ids":sorted(ids),"fixture_sha256":digest(show),
                          "source_files_sha256":[digest(p) for p in source],"eligible_before_pairing":len(pool)}
        print(corpus,len(new),len(pool),flush=True)
    write_json(args.output/"layout-manifest.json",
               {"protocol":PROTOCOL,"parent_binding_sha256":digest(anchor),"reserved_language_sha256":digest(previous),
                "reserved_id_sha256":digest(args.reserved),"panels":panels,"conditions":CONDITIONS,
                "orders":ORDERS,"target_groups":TARGET})


def blocks(tokenizer, scaffold, record, view, reverse):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    sections = list(record["keys"][::(-1 if reverse else 1)])
    parts = {}
    parts["task"] = encode(f"\n\nTask and assignment\n{view['query']}\n")
    parts["roster"] = encode("\n\nCandidate titles\n" + "\n".join(
                          f"{slot}: {row['name']}" for slot,row in zip("AB",sections,strict=True))+"\n")
    parts["body"] = encode("\n\nCandidate passages\n" + "\n\n".join(
                        f"{slot}: {row['passage']}" for slot,row in zip("AB",sections,strict=True))+"\n")
    return {name: [*scaffold[0], *(token for block in order for token in parts[block]), *scaffold[1]]
            for name,order in ORDERS.items()}


def run(work, root, corpus):
    import torch

    from eval_kam_pretrained import pad
    from kam_adapter_preservation import load_registered_model, model_identity

    path = work/"layout-manifest.json"
    metadata = read(path)
    assert metadata["protocol"]==PROTOCOL and tuple(metadata["conditions"])==CONDITIONS
    assert all(tuple(metadata["orders"][name])==order for name,order in ORDERS.items())
    assert torch.cuda.get_device_name()==GPU
    file = work/f"layout-{corpus}.json"
    panel = metadata["panels"][corpus]
    assert digest(file)==panel["fixture_sha256"]
    records = read(file)
    assert [r["id"] for r in records]==panel["group_ids"]
    model, tokenizer = load_registered_model(root)
    identity,revision,_ = model_identity(root)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    letters = [encode(letter) for letter in ("A", "B")]
    assert all(len(token)==1 for token in letters) and letters[0]!=letters[1]
    marker="KAM_CONTENT_BLOCKS"
    message=("Select the candidate that the request refers to. Use the assignment note and candidate titles. "
              "Reply with A or B."+marker+"\n\nChoice:")
    start,end=tokenizer.apply_chat_template([{"role":"user","content":message}],tokenize=False,
                                            add_generation_prompt=True).split(marker)
    scaffold=encode(start),encode(end)
    prompts={mode:[] for mode in ORDERS}
    targets, distances = [], []
    for record in records:
        for condition in CONDITIONS:
            views=record["surface"][condition]
            for view in views:
                for reverse in (0,1):
                    text=blocks(tokenizer,scaffold,record,view,reverse)
                    group=list(text.values())[:-1]
                    assert len(group[0])<=LIMIT and len(set(map(len,group)))==1
                    assert all(Counter(group[0])==Counter(sample) for sample in group[1:])
                    assert len(group[0])>len(text["titles-only"])
                    for mode,sequence in text.items():
                        prompts[mode].append(sequence)
                    distances.append(len(group[0])-len(text["titles-only"]))
                    targets.append(view["gold"]^reverse)

    @torch.inference_mode()
    def predict(items):
        x, mask=pad(items,tokenizer.pad_token_id)
        position=(mask.long().cumsum(-1)-1).clamp_min(0)
        hidden=model.model(input_ids=x,attention_mask=mask,position_ids=position,use_cache=False).last_hidden_state
        logits=model.lm_head(hidden[:,-1])[:,[token[0] for token in letters]].float()
        return logits[:,1]-logits[:,0]

    count=len(targets)
    batch=16
    assert count%batch==0
    pick=sorted(range(count//8),key=lambda i:(len(prompts["body-last"][i*8]),i))
    choices=tuple(ORDERS)
    out={mode:[None]*count for mode in ORDERS}
    times=[]
    for mode in ORDERS:
        predict(prompts[mode][:batch])
    for step in range(0,len(pick),batch//8):
        indexed=[j for i in pick[step:step+batch//8] for j in range(i*8,i*8+8)]
        cut=step//(batch//8)%len(choices)
        durations={}
        for mode in choices[cut:]+choices[:cut]:
            inputs=[prompts[mode][i] for i in indexed]
            torch.cuda.synchronize()
            mark=perf_counter()
            score=predict(inputs)
            torch.cuda.synchronize()
            durations[mode]=(perf_counter()-mark)*1000
            assert torch.isfinite(score).all()
            for i,value in zip(indexed,score.tolist(),strict=True):
                out[mode][i]=value*(2*targets[i]-1)
        times.append(durations)
    write_json(work/f"prompt-layout-{corpus}.json",
               {"protocol":PROTOCOL,"manifest_sha256":digest(path),"input_sha256":digest(file),"gpu":GPU,
                "source_sha256":digest(Path(__file__)),"model":[identity,revision],"rows":count,
                "dropped_body_tokens_median":median(distances),"scores":out,"batch_timings_ms":times})


def summarize(work):
    import numpy as np

    path=work/"layout-manifest.json"
    meta=read(path)
    result, hashes = {}, {}
    rng=np.random.default_rng(731998)
    for corpus in CORPORA:
        raw=work/f"prompt-layout-{corpus}.json"
        run=read(raw)
        panel=meta["panels"][corpus]
        assert run["manifest_sha256"]==digest(path) and run["source_sha256"]==digest(Path(__file__))
        assert run["input_sha256"]==panel["fixture_sha256"] and run["protocol"]==PROTOCOL
        groups=len(panel["group_ids"])
        assert run["rows"]==groups*len(CONDITIONS)*8
        draws=rng.integers(0,groups,size=(10000,groups))
        hashes[raw.stem]=digest(raw)
        values={mode: np.array(run["scores"][mode]).reshape(groups,len(CONDITIONS),4,2) for mode in ORDERS}
        whole={mode:(matrix>0).all(axis=(2,3)) for mode,matrix in values.items()}

        def difference(a,b,mask):
            by_article=(whole[a].astype(float)-whole[b])[:,mask].mean(axis=1)
            return {"estimate":float(by_article.mean()),"ci95_article":np.quantile(by_article[draws].mean(axis=1),(.025,.975)).tolist()}

        conditions = list(range(len(CONDITIONS)))
        contrasts={f"{a}-minus-{b}":difference(a,b,conditions) for a,b in MAJOR}
        result[corpus]={"groups":groups,"gpu":run["gpu"],"model":run["model"],"contrasts":contrasts,
                        "layouts":{mode:{"complete_quartet":dict(zip(CONDITIONS,whole[mode].mean(axis=0).tolist(),strict=True)),
                                    "mirrored_view":dict(zip(CONDITIONS,(x>0).all(axis=-1).mean(axis=(0,2)).tolist(),strict=True)),
                                    "pooled_mirror_quartet":dict(zip(CONDITIONS,
                                        (x.mean(axis=-1)>0).all(axis=-1).mean(axis=0).tolist(),strict=True)),
                                    "pooled_mirror_view":dict(zip(CONDITIONS,
                                        (x.mean(axis=-1)>0).mean(axis=(0,2)).tolist(),strict=True)),
                                    "ties":int((x==0).sum()),
                                    "batch_p50_ms":median(t[mode] for t in run["batch_timings_ms"])} for mode,x in values.items()},
                        "positions_would_advance":contrasts["body-first-minus-body-last"]["estimate"]>=.10 and
                            contrasts["body-first-minus-body-last"]["ci95_article"][0]>0,
                        "recovers_titles_quality":contrasts["body-first-minus-titles-only"]["ci95_article"][0]>-.05}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(path),"raw_sha256":hashes,"corpora":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    prep=sub.add_parser("freeze")
    for name in ("binding","language","reserved","musique","pilot","tokenizer","twowiki","output"):
        prep.add_argument(f"--{name}",type=Path,required=True)
    prep.add_argument("--hotpot",type=Path,action="append",required=True)
    prep.add_argument("--hotpot-dev",type=Path,action="append",required=True)
    score=sub.add_parser("run")
    score.add_argument("work",type=Path)
    score.add_argument("model",type=Path)
    score.add_argument("corpus",choices=CORPORA)
    summary=sub.add_parser("summary")
    summary.add_argument("work",type=Path)
    summary.add_argument("output",type=Path)
    a=p.parse_args()
    if a.mode=="freeze":
        freeze(a)
    elif a.mode=="run":
        run(a.work,a.model,a.corpus)
    else:
        write_json(a.output,summarize(a.work))

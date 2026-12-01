"""Offline frozen FewRel reader with matched fresh and shared-prefix execution."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

PATH = Path(__file__).with_name("protocol.json")
ARMS = ("serial", "full-batch", "prefix-batch")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def input_lock(source):
    manifest = source / "split-manifest.json"
    spec = load(PATH)
    assert digest(manifest) == spec["source_split_sha256"]
    return spec, load(manifest)


def selection(data_root, output):
    spec, manifest = input_lock(data_root)
    design = spec["selection"]
    out = {}
    for family in design["families"]:
        subdir = "p22-sensitivity" if family == "kinship" else "primary"
        meta_path = data_root / subdir / f"labels-{family}.jsonl"
        assert digest(meta_path) == manifest["artifact_commitments"][meta_path.relative_to(data_root).as_posix()]["sha256"]
        groups = {}
        # Selection uses reference identifiers only; never inspect role targets or publisher entity IDs.
        for r in rows(meta_path):
            groups.setdefault(r["pair_id"],{}).setdefault(r["source_id"],[]).append(r["id"])
        ids = sorted(groups, key=lambda key: sha256((design["salt"] + "|" + key).encode()).digest())
        ids = ids[:design["pairs_per_family"]]
        assert len(ids) == design["pairs_per_family"]
        chosen = {p:groups[p] for p in ids}
        picked = {item for group in chosen.values() for sequence in group.values() for item in sequence}
        assert len(picked) == len(ids)*8
        for variant in ("anonymized","literal"):
            name = f"{family}-{variant}"
            reader = data_root / subdir / f"reader-{variant}-{family}.jsonl"
            assert digest(reader) == manifest["artifact_commitments"][reader.relative_to(data_root).as_posix()]["sha256"]
            data = {r["id"]:r for r in rows(reader) if r["id"] in picked}
            assert len(data) == len(picked)
            out[name] = [
                {"pair":p,"groups":[[data[item] for item in views] for _,views in sorted(chosen[p].items())]}
                for p in ids
            ]
    outpath = output / "blind-case-pairs.json"
    output.mkdir(parents=True,exist_ok=True)
    write(outpath, out)
    write(output/"input-lock.json",{"sha256":digest(outpath),"n_families":4,
                                     "pairs_per_family":design["pairs_per_family"],"protocol":digest(PATH),
                                     "reader_code_sha256":digest(Path(__file__)),"n_presentations_all_variants":sum(len(panel)*8 for panel in out.values())})


def render(row, *, literal, padding_text=""):
    assert set(row) == {"id","asked_role","relation_label","relation_gloss","tokens","candidate_spans"}
    tokens, branch, candidates = row["tokens"], [], []
    ordinal = {tuple(r):i for i,r in enumerate(sorted(row["candidate_spans"]))}
    markers = ("Span One","Span Two")
    last=0
    for (start,stop), index in ordinal.items():
        assert last <= start < stop <= len(tokens)
        branch.extend(tokens[last:start])
        body = " ".join(tokens[start:stop])
        branch.append(f"[{markers[index]}: {body}]" if literal else f"[{markers[index]}]")
        last=stop
    branch.extend(tokens[last:])
    for span in row["candidate_spans"]:
        candidates.append(markers[ordinal[tuple(span)]])
    role = row["asked_role"]
    assert role in {"subject","object"}
    user = (
        "Find the marked mention that fills a role in the given directed relation. "
        "The subject is where the relation starts. The object is what the relation points to.\n"
        f"{padding_text}"
        f"Sentence: {' '.join(branch)}\n"
        f"Relation: {row['relation_label']}. {row['relation_gloss']}\n"
        f"Which marked mention is the {role} of this relation?\n"
        f"A. {candidates[0]}\nB. {candidates[1]}\nAnswer with exactly A or B."
    )
    orientation = (1 if candidates[0]==markers[0] else -1)*(1 if role=="subject" else -1)
    return user,orientation


def common_prefix(ids):
    width = next((i for i,col in enumerate(zip(*ids)) if len(set(col))>1), min(map(len,ids)))
    assert 0 < width < min(map(len,ids))
    return width


def generated():
    base = {"relation_label":"director","relation_gloss":"Director of a film in the sentence.",
            "tokens":["Raven","was","directed","by","Alex","."],"candidate_spans":[[0,1],[4,5]]}
    return [
        base | {"asked_role":role,"candidate_spans":base["candidate_spans"][::-1] if flip else base["candidate_spans"],
                "id":f"fixture-{role}-{flip}"}
        for role in ("subject","object") for flip in (False,True)
    ]


class Runner:
    def __init__(self, model_path):
        import mlx.core as mx
        from mlx_lm import load as load_model
        from mlx_lm.models.cache import KVCache, make_prompt_cache
        from importlib.metadata import version

        spec = load(PATH)["model"]
        model_file = model_path / "model.safetensors"
        for basename,label in (("model.safetensors","weights"),("config.json","config"),
                               ("tokenizer.json","tokenizer"),("tokenizer_config.json","tokenizer_config")):
            assert digest(model_path / basename) == spec[label+"_sha256"]
        assert model_file.stat().st_size == 3422777952
        assert mx.metal.is_available()
        self.model,self.tokenizer = load_model(str(model_path))
        self.model.eval()
        self.mx,self.kv_type,self.make_cache = mx, KVCache, make_prompt_cache
        self.labels = [self.tokenizer.encode(option,add_special_tokens=False) for option in ("A","B")]
        assert all(len(a)==1 for a in self.labels) and self.labels[0]!=self.labels[1]
        self.labels = mx.array([a[0] for a in self.labels])
        self.eos = self.tokenizer.eos_token_id
        self.runtime = {"mlx":version("mlx"),"mlx-lm":version("mlx-lm"),"weights_sha256":spec["weights_sha256"],
                        "model_revision":spec["revision"],"device":"Apple Metal"}

    def encode(self,views,variant,padding_text=""):
        data=[]
        for r in views:
            user,direction=render(r,literal=variant=="literal",padding_text=padding_text)
            chat = self.tokenizer.apply_chat_template([{"role":"user","content":user}],
                                                       tokenize=False,add_generation_prompt=True)
            ids = self.tokenizer.encode(chat,add_special_tokens=False)
            for option,word in zip(("A","B"),self.labels.tolist(),strict=True):
                assert self.tokenizer.encode(chat+option,add_special_tokens=False)==ids+[word]
            data.append((ids,direction,r["id"]))
        return data

    def matrix(self,ids):
        width=max(map(len,ids))
        return self.mx.array([seq + [self.eos]*(width-len(seq)) for seq in ids],dtype=self.mx.int32)

    def head(self,last):
        if self.model.args.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(last)
        return self.model.lm_head(last)

    def read(self,ids,cache=None,full_reference=False):
        mx=self.mx
        selector = (mx.arange(len(ids)), mx.array([len(seq)-1 for seq in ids]))
        x=self.matrix(ids)
        if full_reference:
            logits=self.model(x,cache=cache)[selector]
        else:
            hidden=self.model.model(x,cache=cache)[selector]
            logits=self.head(hidden)
        picked=logits[:,self.labels].astype(mx.float32)
        mx.eval(picked)
        return np.asarray(picked)

    def score(self,job,arm):
        mx=self.mx
        if arm=="full-batch":
            return self.read(job)
        if arm=="serial":
            return np.concatenate([self.read([view]) for view in job])
        assert arm=="prefix-batch"
        width=common_prefix(job)
        live=self.make_cache(self.model)
        assert all(type(c) is self.kv_type for c in live)
        self.model.model(self.matrix([job[0][:width]]),cache=live)
        # branch input arrays are immutable copies with the exact per-layer prefix offset
        target=[]
        for cell in live:
            k,v,offset=cell.state
            assert offset==width and len(job)==4
            branch=self.kv_type()
            branch.state=(mx.repeat(k[...,:width,:],4,axis=0),mx.repeat(v[...,:width,:],4,axis=0),offset)
            target.append(branch)
        return self.read([v[width:] for v in job],cache=target)

    def timed(self,inputs,arm):
        mx=self.mx
        base=mx.get_active_memory()
        mx.reset_peak_memory()
        started=perf_counter()
        scores=self.score(inputs,arm)
        wall=perf_counter()-started
        peak=max(0,mx.get_peak_memory()-base)
        return scores, {"seconds":wall,"active_peak_increment_bytes":peak}


def differences(reference,other):
    r=reference[:,0]-reference[:,1]
    b=other[:,0]-other[:,1]
    return {"positionwise_score_bit_equal":int(np.count_nonzero(reference.view(np.uint32)==other.view(np.uint32))),
            "elements":reference.size,"decisions_changed":int(np.count_nonzero(np.sign(r)!=np.sign(b))),
            "maximum_logit_error":float(np.abs(reference-other).max()),
            "maximum_margin_error":float(np.abs(r-b).max())}


def bench_one(runner,encoded,natural_lengths):
    rng=np.random.default_rng(682883)
    inputs=[r[0] for r in encoded]
    ref=runner.score(inputs,"full-batch")
    before={
        name:differences(ref,runner.score(inputs,name))
        for name in ("serial","prefix-batch")
    }
    before["last_hidden_vs_normal_lm_head"]=differences(ref,runner.read(inputs,full_reference=True))
    rows=[]
    for _ in range(8):
        record={}
        for arm in rng.permutation(ARMS):
            actual, dt=runner.timed(inputs,arm)
            record[str(arm)] = dt | differences(ref,actual)
        rows.append(record)
    speed=[1-(r["prefix-batch"]["seconds"]/r["full-batch"]["seconds"]) for r in rows]
    return {"prompt_widths":list(map(len,inputs)),"shared_prefix":common_prefix(inputs),
            "preliminary_output_checks":before,"timing_blocks":rows,"median_paired_prefix_savings":median(speed),
            "timing_blocks_at_least_15pct":sum(x>=.15 for x in speed),"natural_lengths":natural_lengths}


def evaluate_blind(model_path,work,fixture_only):
    path=work/"blind-case-pairs.json"
    split=load(work/"input-lock.json")
    assert split["sha256"]==digest(path) and split["protocol"]==digest(PATH)
    assert split["reader_code_sha256"]==digest(Path(__file__))
    runner=Runner(model_path)
    cases=load(path)
    fixture_path=work/"native-fixtures.json"
    if fixture_only:
        fixture=generated()
        sample=cases["creation-anonymized"][0]["groups"][0]
        assert [render(x,literal=False)[1] for x in fixture]==[1,-1,-1,1]
        short=runner.encode(fixture,"anonymized")
        prefix=common_prefix([r[0] for r in short])
        filler=runner.tokenizer.encode(" The weather was mild at midday."*100,add_special_tokens=False)[:512]
        assert len(filler)==512 and prefix>12
        pad_at=prefix-12
        long=[(ids[:pad_at]+filler+ids[pad_at:],orientation,identifier)
              for ids,orientation,identifier in short]
        assert common_prefix([r[0] for r in long]) == prefix+512
        checks={
            "generated":bench_one(runner,short,False),
            "natural":bench_one(runner,runner.encode(sample,"anonymized"),True),
            "generated_long":bench_one(runner,long,False),
        }
        print("fixture done", {name:{key:round(cell[key],4) for key in
              ("median_paired_prefix_savings","timing_blocks_at_least_15pct")} for name,cell in checks.items()},flush=True)
        write(fixture_path,{"runtime":runner.runtime,"checks":checks,"input_lock":split})
        return
    receipt=load(fixture_path)
    assert receipt["runtime"]==runner.runtime and receipt["input_lock"]==split
    private={}
    start=perf_counter()
    for panel,examples in cases.items():
        variant=panel.split("-")[1]
        private[panel]=[]
        for item in examples:
            groups=[]
            for group in item["groups"]:
                inspected=runner.encode(group,variant)
                inputs=[x[0] for x in inspected]
                full=runner.score(inputs,"full-batch")
                cached=runner.score(inputs,"prefix-batch")
                delta=differences(full,cached)
                groups.append({"views":[{"id":case_id,"direction":direction,"logits":margin.tolist()}
                                        for (_,direction,case_id),margin in zip(inspected,full,strict=True)],
                               "fidelity":delta,"prefix":common_prefix(inputs),"lengths":list(map(len,inputs))})
            private[panel].append({"pair":item["pair"],"groups":groups})
        print("Scored",panel,len(private[panel]),flush=True)
    raw=work/"blind-scores.json"
    write(raw,private)
    write(work/"score-seal.json",{"blind_scores_sha256":digest(raw),"fixtures_sha256":digest(work/"native-fixtures.json"),
          "protocol_sha256":digest(PATH),"wall_seconds":perf_counter()-start,"no_role_targets_in_reader_phase":True})


def aggregate(source,work,output):
    spec, original=input_lock(source)
    scored=work/"blind-scores.json"
    seal=load(work/"score-seal.json")
    assert seal["blind_scores_sha256"]==digest(scored) and seal["protocol_sha256"]==digest(PATH)
    checks=work/"native-fixtures.json"
    assert digest(checks)==seal["fixtures_sha256"]
    payload=load(scored)
    out={}
    all_changes=0
    for family in spec["selection"]["families"]:
        subdir="p22-sensitivity" if family=="kinship" else "primary"
        gold_path=source/subdir/f"labels-{family}.jsonl"
        assert digest(gold_path)==original["artifact_commitments"][gold_path.relative_to(source).as_posix()]["sha256"]
        labels={r["id"]:r for r in rows(gold_path)}
        for variant in ("anonymized","literal"):
            panel=f"{family}-{variant}"
            raw_group, pooled_group, all_m, source_rows = [],[],[],[]
            changes, bits, coordinates, max_logit, max_margin, prefixes = 0,0,0,0.,0.,[]
            for pair in payload[panel]:
                pair_raw,pair_pooled=[],[]
                assert len(pair["groups"])==2
                for group in pair["groups"]:
                    margins,aligned=[],[]
                    fidelity=group["fidelity"]
                    changes+=fidelity["decisions_changed"]
                    bits+=fidelity["positionwise_score_bit_equal"]
                    coordinates+=fidelity["elements"]
                    max_logit=max(max_logit,fidelity["maximum_logit_error"])
                    max_margin=max(max_margin,fidelity["maximum_margin_error"])
                    prefixes.append(group["prefix"])
                    source_ok=None
                    for v in group["views"]:
                        label=labels[v["id"]]
                        assert label["pair_id"]==pair["pair"]
                        m=v["logits"][0]-v["logits"][1]
                        expected=(1 if label["head_first"] else -1)
                        source_ok=expected if source_ok is None else source_ok
                        assert source_ok==expected
                        margins.append(m*(1-2*label["gold_slot"]))
                        aligned.append(m*v["direction"]*expected)
                    assert margins==aligned and len(margins)==4
                    pair_raw.append(all(v>0 for v in margins))
                    pair_pooled.append(mean(aligned)>0)
                    all_m.extend(margins)
                    source_rows.append(mean(aligned))
                raw_group.append(all(pair_raw))
                pooled_group.append(all(pair_pooled))
            all_changes+=changes
            stage={"pairs":len(raw_group),"raw_complete_pair_em":mean(raw_group),
                   "pooled_complete_pair_em":mean(pooled_group),"raw_view_accuracy":float(np.mean(np.asarray(all_m)>0)),
                   "pooled_per_source_accuracy":float(np.mean(np.asarray(source_rows)>0)),
                   "raw_view_nll":float(np.logaddexp(0.,-np.asarray(all_m)).mean()),
                   "pooled_per_source_nll":float(np.logaddexp(0.,-np.asarray(source_rows)).mean()),
                   "runtime_fidelity":{"changed_decisions":changes,"bit_exact_logits":bits,"logit_elements":coordinates,
                                       "max_logit_abs_difference":max_logit,"max_margin_abs_difference":max_margin,
                                       "median_shared_prefix":median(prefixes)}}
            out[panel]=stage
    audit=load(checks)
    names=("natural","generated_long")
    timing_pass=all(audit["checks"][name]["median_paired_prefix_savings"]>=.15 and
                    audit["checks"][name]["timing_blocks_at_least_15pct"]>=6 for name in names)
    result={"scores":out,"fixture":audit,"score_seal_sha256":digest(work/"score-seal.json"),
            "changed_natural_decisions":all_changes,"fidelity_gate_pass":all_changes==0,
            "timing_gate_pass":timing_pass,"combined_prefix_gate_pass":all_changes==0 and timing_pass}
    write(output,result)
    print({k:(v["raw_complete_pair_em"],v["pooled_complete_pair_em"],v["runtime_fidelity"]["changed_decisions"])
           for k,v in out.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","fixture","score","summarize"))
    p.add_argument("--source",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--work",required=True,type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.stage=="prepare":
        selection(a.source,a.work)
    elif a.stage in ("fixture","score"):
        evaluate_blind(a.model,a.work,a.stage=="fixture")
    else:
        aggregate(a.source,a.work,a.output)


if __name__=="__main__":
    main()

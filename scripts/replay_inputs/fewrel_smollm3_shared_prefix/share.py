"""Check one-shot KV append and score or time fresh four-view inputs on SmolLM3."""
import argparse
from hashlib import sha256
import importlib.util
import inspect
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import replicate

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "native_prefix_lowcopy" / "lowcopy.py"
SPEC = HERE / "protocol.json"
native = replicate.native
ARMS = ("full-batch", "repeat-prefix", "one-shot-prefix")


def attach_old():
    spec = importlib.util.spec_from_file_location("stock_one_shot",OLD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sources(deps):
    installed = ("mlx_lm/models/smollm3.py","mlx_lm/models/llama.py",
                 "mlx_lm/models/cache.py","mlx_lm/models/base.py","mlx/core.cpython-311-darwin.so")
    pinned = [Path(__file__),SPEC,OLD,OLD.parent.parent / "native_prefix_timing_panel" / "panel.py",
              Path(replicate.__file__),replicate.PROTOCOL,replicate.MODEL_LOCK,replicate.REPAIR,replicate.repair.CORE]
    return {"study_sha256":{p.name:native.digest(p) for p in pinned},
            "runtime_sha256":{p:native.digest(deps / p) for p in installed}}


def selection(work, reserved, deps):
    spec = native.load(SPEC)
    key = reserved / "input-seal.json"
    blind = reserved / "blind.json"
    assert native.digest(blind) == native.load(key)["blind_sha256"]
    eligibility = native.load(reserved / "aggregate.json")
    assert eligibility["input_seal_sha256"] == native.digest(key) and not eligibility["was_timed"]
    candidates = native.load(blind)
    cohorts = {}
    for family in spec["natural"]["families"]:
        series = sorted(candidates[family],key=lambda x:sha256(
            f"{spec['natural']['salt']}|{x['pair']}".encode()).digest())
        assert len(series)==12
        picked = series[:spec["natural"]["pairs_per_family"]]
        assert all(len(p["groups"])==2 for p in picked) and all(len(rows)==4 for p in picked for rows in p["groups"])
        cohorts[family] = picked
    work.mkdir(mode=0o700,parents=True,exist_ok=True)
    out = work / "blind.json"
    native.write(out,cohorts)
    native.write(work / "input-seal.json",sources(deps)|{
        "previous_reservation_sha256":native.digest(key),
        "prior_ineligibility_receipt_sha256":native.digest(reserved / "aggregate.json"),
        "blind_sha256":native.digest(out),"pairs":sum(map(len,cohorts.values())),
        "gold_opened":False,
    })
    print("Reserved natural cases, no model run",sum(map(len,cohorts.values())),flush=True)


class CacheReader(replicate.Larger):
    def __init__(self,model,deps):
        super().__init__(model)
        from mlx_lm.models import base, cache, llama, smollm3

        assert all(os.environ.get(k)=="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE"))
        for item,name in ((self.mx,"mlx/core.cpython-311-darwin.so"),(base,"mlx_lm/models/base.py"),
                          (smollm3,"mlx_lm/models/smollm3.py"),(llama,"mlx_lm/models/llama.py"),
                          (cache,"mlx_lm/models/cache.py")):
            assert Path(inspect.getfile(item)).resolve()==(deps / name).resolve()
        assert type(self.model) is smollm3.Model
        self.kv_type=cache.KVCache
        self.make_cache=cache.make_prompt_cache
        self.oneshot=attach_old().cache_type(self.mx,self.kv_type)

    def score_cache(self,job,route):
        if route == "full-batch":
            return self.read(job)
        assert len(job)==4 and route in ARMS
        width=native.common_prefix(job)
        live=self.make_cache(self.model)
        assert all(type(c) is self.kv_type for c in live)
        self.model.model(self.matrix([job[0][:width]]),cache=live)
        branches=[]
        for cache in live:
            k,v,offset=cache.state
            assert offset==width and k is not None and v is not None
            k,v=(a[...,:width,:] for a in (k,v))
            if route=="one-shot-prefix":
                branches.append(self.oneshot(k,v,width))
            else:
                branch=self.kv_type()
                branch.state=(self.mx.repeat(k,4,axis=0),self.mx.repeat(v,4,axis=0),width)
                branches.append(branch)
        return self.read([view[width:] for view in job],cache=branches)


def difference(x,y):
    assert x.dtype==y.dtype==np.float32 and x.shape==y.shape==(4,2)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    equality=x.view(np.uint32)==y.view(np.uint32)
    samechoice=np.sign(x[:,0]-x[:,1])==np.sign(y[:,0]-y[:,1])
    return {"answer_logit_bits_equal":int(equality.sum()),"answer_logit_bits_total":int(equality.size),
            "choice_or_tie_changes":int((~samechoice).sum()),"choices_total":int(samechoice.size),
            "max_abs_logit_delta":float(np.max(np.abs(x-y)))}


def comparisons(scores):
    return {"append_vs_repeat":difference(scores["one-shot-prefix"],scores["repeat-prefix"]),
            "append_vs_full":difference(scores["one-shot-prefix"],scores["full-batch"])}


def generated(reader,design):
    rng=np.random.default_rng(design["seed"])
    fixture=[]
    mx=reader.mx
    for total,width in design["shapes"]:
        repeat_row=rng.integers(100,16000,size=width).tolist()
        rows=[repeat_row+[40+i]+rng.integers(100,16000,size=total-width-1).tolist() for i in range(4)]
        assert native.common_prefix(rows)==width
        scores={arm:reader.score_cache(rows,arm) for arm in ARMS}
        fixture.append({"tokens":total,"prefix":width,"comparison":comparisons(scores)})
    raw=[]
    for width,suffix in ((127,1),(256,129),(333,299)):
        def keys(batch,tokens):
            a=rng.standard_normal((batch,4,tokens,64),dtype=np.float32)
            a.reshape(-1)[::127]=-0.0
            return mx.array(a).astype(mx.bfloat16)
        k,v,sk,sv = (keys(n,t) for n,t in ((1,width),(1,width),(4,suffix),(4,suffix)))
        stock=reader.kv_type()
        stock.state=(mx.repeat(k,4,axis=0),mx.repeat(v,4,axis=0),width)
        test=reader.oneshot(k,v,width)
        gold=stock.update_and_fetch(sk,sv)
        found=test.update_and_fetch(sk,sv)
        mx.eval(*gold,*found)
        changes=sum(int((np.asarray(a.astype(mx.float32)).view(np.uint32)!=
                         np.asarray(b.astype(mx.float32)).view(np.uint32)).sum()) for a,b in zip(gold,found,strict=True))
        count=sum(int(a.size) for a in gold)
        assert test.offset==stock.offset==width+suffix
        assert test.keys.shape[2]==test.values.shape[2]==width+suffix
        raw.append({"prefix":width,"suffix":suffix,"elements":count,"different_elements":changes,
                    "stock_capacity":stock.keys.shape[2],"one_shot_capacity":test.keys.shape[2]})
    return fixture,raw


def check(work,deps):
    lock=native.load(work / "input-seal.json")
    assert sources(deps)=={k:lock[k] for k in ("study_sha256","runtime_sha256")}
    assert native.digest(work / "blind.json")==lock["blind_sha256"]
    return native.load(SPEC),lock


def fixture(work,model,deps):
    spec,_=check(work,deps)
    reader=CacheReader(model,deps)
    items,raw=generated(reader,spec["generated"])
    admitted=all(r["different_elements"]==0 for r in raw) and all(
        x["comparison"]["append_vs_repeat"]["answer_logit_bits_equal"]==8 for x in items)
    result={"input_seal_sha256":native.digest(work / "input-seal.json"),
            "runtime":reader.runtime,"raw_cache":raw,"generated_output":items,"natural_admitted":admitted}
    native.write(work / "generated-result.json",result)
    print({"natural_admitted":admitted,"full_match_generated_logits":sum(
          x["comparison"]["append_vs_full"]["answer_logit_bits_equal"] for x in items)},flush=True)


def summarize(records, spec):
    readings=[block["fidelity"] for row in records for block in row["blocks"]]
    ratios={}
    for baseline,field in (("repeat-prefix","append_vs_repeat"),("full-batch","append_vs_full")):
        walls,peaks=[],[]
        for case in records:
            walls.append(median(block["wall_seconds"]["one-shot-prefix"]/block["wall_seconds"][baseline] for block in case["blocks"]))
            peaks.append(median(block["incremental_bytes"]["one-shot-prefix"]/block["incremental_bytes"][baseline] for block in case["blocks"]))
        accuracy=[cell[field] for cell in readings]
        equal=sum(cell["answer_logit_bits_equal"] for cell in accuracy)
        denom=sum(cell["answer_logit_bits_total"] for cell in accuracy)
        decision=sum(cell["choice_or_tie_changes"] for cell in accuracy)
        ratios[baseline]={"paired_median_elapsed_ratio":median(walls),"paired_median_peak_ratio":median(peaks),
                          "answer_logit_bits_equal":equal,"answer_logit_bits_total":denom,
                          "decision_or_tie_changes":decision,
                          "max_abs_answer_logit_delta":max(x["max_abs_logit_delta"] for x in accuracy)}
    gates=spec["gates"]
    repeat=ratios["repeat-prefix"]
    full=ratios["full-batch"]
    repeat["registered_pass"]=(repeat["answer_logit_bits_equal"]==repeat["answer_logit_bits_total"] and
        repeat["paired_median_elapsed_ratio"]<=gates["existing_prefix_elapsed_ratio_max"] and
        repeat["paired_median_peak_ratio"]<=gates["existing_prefix_memory_peak_ratio_max"])
    full["registered_pass"]=(full["answer_logit_bits_equal"]==full["answer_logit_bits_total"] and
        full["paired_median_elapsed_ratio"]<=gates["full_reference_elapsed_ratio_max"] and
        full["paired_median_peak_ratio"]<=gates["full_reference_peak_ratio_max"])
    return ratios


def time(work,model,deps):
    spec, lock=check(work,deps)
    path=work / "generated-result.json"
    admitted=native.load(path)
    assert admitted["input_seal_sha256"]==native.digest(work / "input-seal.json")
    assert admitted["natural_admitted"]
    reader=CacheReader(model,deps)
    assert reader.runtime==admitted["runtime"]
    jobs=[(family,rows) for family,pairs in native.load(work / "blind.json").items() for pair in pairs for rows in pair["groups"]]
    assert len(jobs)==2*lock["pairs"]
    rng=np.random.default_rng(spec["schedule_seed"])
    tests=[{"family":family,"blocks":[]} for family,_ in jobs]
    for iteration in range(spec["warmups_per_case"]+spec["measured_blocks"]):
        for i in rng.permutation(len(jobs)):
            row=tests[i]
            _,rows=jobs[i]
            scores, times, peaks = {},{},{}
            for arm in rng.permutation(ARMS):
                mx=reader.mx
                baseline=mx.get_active_memory()
                mx.reset_peak_memory()
                start=perf_counter()
                tokens=[reader.view(r,"role_phrase")[0] for r in rows]
                scores[arm]=reader.score_cache(tokens,arm)
                times[arm]=perf_counter()-start
                peaks[arm]=mx.get_peak_memory()-baseline
                assert peaks[arm]>0
            if iteration < spec["warmups_per_case"]:
                row["shared_prefix_tokens"]=native.common_prefix(tokens)
                row["longest_prompt_tokens"]=max(map(len,tokens))
                row["warmup_fidelity"]=comparisons(scores)
            else:
                row["blocks"].append({"wall_seconds":times,"incremental_bytes":peaks,"fidelity":comparisons(scores)})
        print(f"Completed sweep {iteration+1}",flush=True)
    ratios=summarize(tests,spec)
    report={"input_seal_sha256":native.digest(work / "input-seal.json"),
            "fixture_sha256":native.digest(path),"runtime":reader.runtime,"natural_timed_quartets":len(jobs),
            "per_quartet_summary":tests,"comparisons":ratios,"gold_opened":False}
    native.write(work / "timing-aggregate.json",report)
    print(ratios,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("select","fixture","time"))
    for name in ("work","reserved","model","deps"):
        p.add_argument(f"--{name}",type=lambda v:Path(v).resolve(),required=name in ("work","deps"))
    a=p.parse_args()
    if a.stage=="select":
        selection(a.work,a.reserved,a.deps)
    elif a.stage=="fixture":
        fixture(a.work,a.model,a.deps)
    else:
        time(a.work,a.model,a.deps)

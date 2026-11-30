#!/usr/bin/env python3
"""Compare final-only and distributed-layer evidence scores at the same readout width."""

import argparse
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from diagnose_kam_qasper_projection_width import projection_fit
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, MAX_SHARD, SEEDS, keyed, read

PROTOCOL = "kam-multilayer-evidence-probe-v1"
ARMS = ("final-512","layers-512")
CONTROLS = ("full-width","original-margin")
POLICIES = ("tail-32","flash")
PROJECTION_SEED = 733027
DEPTHS = (7,15,23,31)
DIM = 4096
PER_DEPTH = 128
VIEWS = ("removed","sham")


def freeze(qasper,nq,output):
    scientific=read(qasper)
    natural=read(nq)
    assert natural["protocol"]=="kam-nq-independent-wide-evidence-probe-v1"
    chosen={phase:[r for r in scientific["cases"][phase] if "views_sha256" in r]
            for phase in ("train","calibration","test")}
    topics={phase:{r["title_sha256"] for r in cases} for phase,cases in chosen.items()}
    assert {p:len(r) for p,r in chosen.items()}=={"train":62,"calibration":16,"test":44}
    assert all(len(topics[p])==len(rows) for p,rows in chosen.items())
    assert topics["train"].isdisjoint(topics["calibration"]|topics["test"]) and topics["test"].isdisjoint(topics["calibration"])
    assert len(natural["cases"])==56
    write_json(output,{"protocol":PROTOCOL,"qasper_sha256":digest(qasper),"nq_sha256":digest(nq),
        "nq_tokens_sha256":natural["fixture_sha256"],"qasper_tokens_sha256":scientific["files_sha256"],
        "cohorts":{phase:[r["title_sha256"] for r in rows] for phase,rows in chosen.items()},
        "natural_titles":[r["title_sha256"] for r in natural["cases"]],"seeds":SEEDS,
        "arm_width":PER_DEPTH*len(DEPTHS),"depths_zero_indexed":DEPTHS,"projection_seed":PROJECTION_SEED})


def read_cases(path, expected, frozen, label):
    rows=read(path)
    assert digest(path)==frozen
    key="question_id" if label=="qasper" else "id"
    assert [r[key] for r in rows]==[r[key] for r in expected]
    for row in rows:
        if "views" in row:
            assert all(keyed(row["views"][mode])==row["views_sha256"][mode] for mode in VIEWS)
    return rows


def projectors():
    rng=np.random.default_rng(PROJECTION_SEED)
    draw=rng.integers(0,2,(DIM,len(DEPTHS)*PER_DEPTH),dtype=np.int8)
    return (2*draw.astype(np.float32)-1)/np.sqrt(np.float32(DIM))


def run(work,qasper,nq,root,source,checkpoints,seed,phase):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention,batch_tokens
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS,load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest=work/"multilayer-evidence-manifest.json"
    spec=read(manifest)
    assert spec["protocol"]==PROTOCOL and torch.cuda.get_device_name()==GPU
    path=qasper/"manifest.json"
    assert digest(path)==spec["qasper_sha256"]
    qasp=read(path)
    fitted=read(qasper/"choice.json")
    full_lock=nq/"qasper-full-width-lock.json"
    width=read(full_lock)
    assert width["checkpoint_sha256"]==fitted["adapter_sha256"] and width["qasper_manifest_sha256"]==digest(path)

    @contextmanager
    def layer_outputs(model,indices,positions):
        samples={}
        handles=[]
        try:
            for depth in DEPTHS[:-1]:
                def remember(_module,_inputs,result,depth=depth):
                    tensor=result[0] if isinstance(result,tuple) else result
                    samples[depth]=tensor[indices,positions].float()
                handles.append(model.model.layers[depth].register_forward_hook(remember))
            yield samples
        finally:
            for h in handles:
                h.remove()

    def capture(attention,model,selected,view,first_token,matrix):
        assert selected and len(selected)<=BATCH
        batch=selected+selected[-1:]*(BATCH-len(selected))
        rows=[{"ids":r["ids"] if view=="intact" else r["views"][view]} for r in batch]
        data,indices,cursor,_=batch_tokens(attention,rows)
        pos=cursor-1
        with layer_outputs(model,indices,pos) as sampled:
            with mixed_precision():
                last=model.model(input_ids=data,use_cache=False).last_hidden_state[indices,pos]
        assert set(sampled)==set(DEPTHS[:-1])
        logits=unembed(model,last)
        assert torch.isfinite(logits).all() and last.shape==(BATCH,DIM)
        last=last.float()
        sampled[DEPTHS[-1]]=last
        final_blocks=[last @ projection for projection in matrix]
        final_only=torch.cat(final_blocks,dim=-1)
        earlier=[sampled[depth] @ projection for depth,projection in zip(DEPTHS[:-1],matrix[:-1],strict=True)]
        distributed=torch.cat((*earlier,final_blocks[-1]),dim=-1)
        finish=canonical_margin(logits,first_token)
        retain=len(selected)
        return {"final-512":final_only[:retain],"layers-512":distributed[:retain],
                "full-width":last[:retain],"original-margin":finish[:retain]}

    arrays={}
    lock=work/"multilayer-probe-choice.json"
    with torch.inference_mode():
        _,model,stack,_,receipt=load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert receipt["adapter_sha256"]==fitted["adapter_sha256"][str(seed)]
        assert model.config.hidden_size==DIM and len(model.model.layers)==len(DEPTHS)*8
        attention=RaggedAttention(model)
        stack.context(None,False)
        tokenizer,token_path=load_locked_tokenizer(root)
        assert digest(token_path)==qasp["source_inputs"]["tokenizer_sha256"]
        marker=tokenizer.encode("INSUFFICIENT",add_special_tokens=False)[0]
        proj=tuple(x.contiguous() for x in torch.from_numpy(projectors()).cuda().split(PER_DEPTH,dim=-1))
        with attention.installed():
            if phase=="fit":
                attention.mode="tail-32"
                for partition in ("train","calibration"):
                    cases=read_cases(qasper/f"{partition}.json",qasp["cases"][partition],
                                     spec["qasper_tokens_sha256"][partition],"qasper")
                    for view in ((*VIEWS,"intact") if partition=="train" else VIEWS):
                        for batch in range(0,len(cases),MAX_SHARD):
                            base=cases[batch:batch+MAX_SHARD]
                            keep=base if view=="intact" else [r for r in base if "views" in r]
                            for start in range(0,len(keep),BATCH):
                                features=capture(attention,model,keep[start:start+BATCH],view,marker,proj)
                                for arm in ARMS:
                                    arrays.setdefault(f"{partition}_{view}_{arm}",[]).append(features[arm].cpu().numpy())
            else:
                frozen=read(lock)
                assert frozen["protocol"]==PROTOCOL and frozen["manifest_sha256"]==digest(manifest)
                assert frozen["full_width_sha256"]==digest(full_lock) and frozen["checkpoint_sha256"]==fitted["adapter_sha256"]
                if phase=="qasper":
                    public=qasp["cases"]["test"]
                    cases=read_cases(qasper/"test.json",public,spec["qasper_tokens_sha256"]["test"],phase)
                    cases=[r for r in cases if "views" in r]
                    keys=spec["cohorts"]["test"]
                else:
                    nqp=nq/"witness-edit-manifest.json"
                    assert digest(nqp)==spec["nq_sha256"]
                    public=read(nqp)["cases"]
                    cases=read_cases(nq/"witness-edit-fixture.json",public,spec["nq_tokens_sha256"],phase)
                    keys=spec["natural_titles"]
                assert [r["title_sha256"] for r in cases]==keys
                weights={arm:torch.tensor(frozen["weights"][arm],device="cuda",dtype=torch.float32) for arm in ARMS}
                weights["full-width"]=torch.tensor(width["weights"],device="cuda",dtype=torch.float32)
                for mode in POLICIES:
                    attention.mode=mode
                    for start in range(0,len(cases),BATCH):
                        batch=cases[start:start+BATCH]
                        keep,sham=(capture(attention,model,batch,view,marker,proj) for view in VIEWS)
                        for arm in (*ARMS,*CONTROLS):
                            delta=keep[arm]-sham[arm]
                            outcome=delta if arm=="original-margin" else delta @ weights[arm]
                            arrays.setdefault(f"{mode}_{arm}",[]).append(outcome.tolist())
    info={"protocol":PROTOCOL,"seed":seed,"phase":phase,"manifest_sha256":digest(manifest),
          "adapter_sha256":receipt["adapter_sha256"],"source_sha256":digest(Path(__file__))}
    if phase=="fit":
        artifact=work/f"multilayer-captures-{seed}.npz"
        np.savez_compressed(artifact,**{key:np.concatenate(parts,axis=0) for key,parts in arrays.items()})
        info|={"feature_sha256":digest(artifact)}
    else:
        info|={"cutoff_sha256":digest(lock),"title_sha256":keys,
               "scores":{key:[item for part in parts for item in part] for key,parts in arrays.items()}}
    write_json(work/f"multilayer-{phase}-{seed}.json",info)


def fit(work,full,prespecified,out):
    manifest=work/"multilayer-evidence-manifest.json"
    spec=read(manifest)
    full_meta=read(full)
    qasper=read(prespecified)
    assert qasper["adapter_sha256"]==full_meta["checkpoint_sha256"]
    fit_data, file_hashes=[], {}
    for seed in SEEDS:
        path=work/f"multilayer-fit-{seed}.json"
        note=read(path)
        raw=work/f"multilayer-captures-{seed}.npz"
        assert (note["protocol"],note["seed"],note["phase"])==(PROTOCOL,seed,"fit")
        assert note["manifest_sha256"]==digest(manifest) and note["feature_sha256"]==digest(raw)
        assert note["adapter_sha256"]==qasper["adapter_sha256"][str(seed)]
        with np.load(raw,allow_pickle=False) as content:
            fit_data.append({k:content[k].astype(np.float64) for k in content})
        file_hashes[path.stem]=digest(path)
    train={key:np.stack([p[key] for p in fit_data]) for key in fit_data[0]}
    weights, stats={}, {}
    for arm in ARMS:
        fit_rows=train[f"train_intact_{arm}"]
        scale=np.sqrt(32/fit_rows.shape[-1])/np.maximum(.1,fit_rows.reshape(-1,fit_rows.shape[-1]).std(axis=0))
        train_d=(train[f"train_removed_{arm}"]-train[f"train_sham_{arm}"])*scale
        assert train_d.shape==(len(SEEDS),len(spec["cohorts"]["train"]),spec["arm_width"])
        w,residual=projection_fit(train_d.reshape(-1,train_d.shape[-1]))
        actual=(w*scale).astype(np.float32)
        coeff=train[f"calibration_removed_{arm}"]-train[f"calibration_sham_{arm}"]
        accuracy=((coeff@actual)>0)+.5*((coeff@actual)==0)
        stats[arm]={"gradient_residual":residual,"calibration_pairs":article_ci(accuracy,np.array(spec["cohorts"]["calibration"]))}
        weights[arm]=actual.tolist()
    assert not list(work.glob("multilayer-qasper-731*.json")) and not list(work.glob("multilayer-natural-questions-731*.json"))
    write_json(out,{"protocol":PROTOCOL,"locked_at":datetime.now().astimezone().isoformat(timespec="seconds"),
        "manifest_sha256":digest(manifest),"fit_receipt_hashes":file_hashes,"full_width_sha256":digest(full),
        "checkpoint_sha256":qasper["adapter_sha256"],"weights":weights,"development":stats})


def summarize(work):
    manifest=work/"multilayer-evidence-manifest.json"
    spec=read(manifest)
    fit_lock=work/"multilayer-probe-choice.json"
    lock=read(fit_lock)
    assert lock["manifest_sha256"]==digest(manifest)
    results, hashes={}, {}
    for phase in ("qasper","natural-questions"):
        papers=spec["cohorts"]["test"] if phase=="qasper" else spec["natural_titles"]
        assembled=[]
        for seed in SEEDS:
            path=work/f"multilayer-{phase}-{seed}.json"
            info=read(path)
            assert (info["protocol"],info["seed"],info["phase"])==(PROTOCOL,seed,phase)
            assert info["manifest_sha256"]==digest(manifest) and info["cutoff_sha256"]==digest(fit_lock)
            assert info["adapter_sha256"]==lock["checkpoint_sha256"][str(seed)] and info["title_sha256"]==papers
            assembled.append(info["scores"])
            hashes[path.stem]=digest(path)
        out={}
        for policy in POLICIES:
            values={arm:np.array([r[f"{policy}_{arm}"] for r in assembled]) for arm in (*ARMS,*CONTROLS)}
            assert all(v.shape==(len(SEEDS),len(papers)) and np.isfinite(v).all() for v in values.values())
            directions={a:(v>0)+.5*(v==0) for a,v in values.items()}
            changed=directions[ARMS[1]]-directions[ARMS[0]]
            delta=article_ci(changed,np.array(papers))
            by_seed=changed.mean(axis=1).tolist()
            out[policy]={"directions":{k:article_ci(v,np.array(papers)) for k,v in directions.items()},
                "layers_minus_final":delta,"layers_minus_final_by_seed":by_seed,
                "passes_gain_gate":delta["article_mean"]>=.05 and delta["article_bootstrap95_given_seeds"][0]>0
                and sum(x>0 for x in by_seed)>=2}
        results[phase]=out
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"choice_sha256":digest(fit_lock),
        "raw_sha256":hashes,"held_out":results,"passes_both_corpora":all(p["tail-32"]["passes_gain_gate"] for p in results.values())}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    configs=(("freeze",("qasper","nq","output")),("run",("work","qasper","nq","root","source","checkpoints")),
             ("fit",("work","full","prespecified","output")),("summary",("work","output")))
    for action,args in configs:
        c=sub.add_parser(action)
        for name in args:
            c.add_argument(name,type=Path)
        if action=="run":
            c.add_argument("seed",type=int,choices=SEEDS)
            c.add_argument("phase",choices=("fit","qasper","natural-questions"))
    args=cli.parse_args()
    if args.action=="freeze":
        freeze(args.qasper,args.nq,args.output)
    elif args.action=="run":
        run(args.work,args.qasper,args.nq,args.root,args.source,args.checkpoints,args.seed,args.phase)
    elif args.action=="fit":
        fit(args.work,args.full,args.prespecified,args.output)
    else:
        write_json(args.output,summarize(args.work))

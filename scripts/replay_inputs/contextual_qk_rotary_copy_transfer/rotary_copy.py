"""Matched additive versus post-SiLU rotary fits on a sealed two-digit copy task."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import importlib.util
import json
from math import log
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time, time

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"
LOCK = ROOT / "execution-lock.json"
MIN, MAX = -241, 273


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sources(parent):
    cfg = read(PROTOCOL)
    require(read(LOCK) == {"code_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL)},
            "Execution lock differs")
    require(all(digest(parent / n) == pin for n, pin in cfg["parent_pins_sha256"].items()), "Parent source differs")
    require(digest(ROOT / "DESIGN.md") == cfg["design_sha256"], "Approved design differs")
    spec = importlib.util.spec_from_file_location("parent_contextual_geometry", parent / "runner.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    torch = old.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    original = old.verify_execution()
    return cfg, old, original


def combinations():
    novel = np.asarray([4+8*h+l for h in range(4) for l in (2*h,2*h+1)], dtype=np.int64)
    return np.asarray(sorted(set(range(4,36))-set(novel)), dtype=np.int64), novel


def generate(delay_grid, n, width, seed, split):
    rng = np.random.default_rng(np.random.SeedSequence([5271229,seed,split,width]))
    delays = np.resize(delay_grid, n).copy()
    rng.shuffle(delays)
    tokens = rng.integers(0,8,size=(n,width),dtype=np.uint8)
    tokens[:,0] = 65
    tokens[:,-2] = 40+(delays-4)//8
    tokens[:,-1] = 48+(delays-4)%8
    label = tokens[np.arange(n),width-1-delays]
    return tokens,label,delays


def validate_episode(data, grid):
    x,y,d = data
    n, width = x.shape
    event = width-1-d
    require(np.all(x[:,0]==65) and np.all(x[:,1:-2]<8) and y.shape==d.shape==(n,)
            and np.all(event>0) and np.all(event<width-2), "Invalid marker, event, or answer")
    require(np.array_equal(4+8*(x[:,-2].astype(np.int64)-40)+(x[:,-1].astype(np.int64)-48),d)
            and np.array_equal(x[np.arange(n),event],y), "Copy event does not follow literal two-digit code")
    counts = dict(sorted(Counter(d.tolist()).items()))
    require(set(counts)==set(grid) and max(counts.values())-min(counts.values())<=1, "Delay coverage or balance differs")
    return counts


def cropped(data):
    x,y,d = data
    short=x[:,-48:].copy()
    short[:,0]=65
    return short,y,d


def save_panel(work, name, data, grid):
    path=work/name
    counts=validate_episode(data,grid)
    with path.open("xb") as handle:
        np.savez(handle,x=data[0],y=data[1],d=data[2])
    return {"archive_sha256":digest(path),"counts":counts,"width":data[0].shape[1],"size":len(data[0])}


def open_panel(work, name, lock):
    path=work/name
    require(digest(path)==lock["arrays"][name]["archive_sha256"],"Opened array differs from prefit seal")
    with np.load(path,allow_pickle=False) as data:
        return tuple(data[k] for k in ("x","y","d"))


def rotate(x, c, s, torch):
    left,right=x[...,0::2],x[...,1::2]
    return torch.stack((left*c-right*s,left*s+right*c),dim=-1).flatten(-2)


def add_shift_table(net, torch):
    from kam.transformer.layers import SinusoidalPosition
    from kam.transformer.positional_controls import TranslatedSinusoid
    old = net.position.table
    positive = SinusoidalPosition(MAX, net.config.d_model).table
    positive[:len(old)].copy_(old)
    position = TranslatedSinusoid(net.config.d_model, minimum=MIN, maximum=MAX)
    with torch.no_grad():
        position.table[-MIN:].copy_(positive)
        negative = positive[torch.arange(-MIN,0,-1)].clone()
        negative[:,0::2].neg_()
        position.table[:-MIN].copy_(negative)
    require(torch.equal(position.table[-MIN:-MIN+len(old)],old),"Additive native table changed")
    return position


def make_model(old, original, seed, arm):
    torch=old.torch
    from kam.transformer.positional_controls import angles
    net=old.underlying(original,seed,"T4")

    class PairedAttention(old.ContextualAttention):
        """Reuse the inherited packed parameters with one optional post-map rotation."""
        def __init__(self, stock):
            super().__init__(stock,"silu2","silu2")
            self.relative=arm=="rotary"
            self.offset=0
            if self.relative:
                phase=angles(self.head_width,MIN,MAX)
                self.register_buffer("cosine",phase.cos(),persistent=False)
                self.register_buffer("sine",phase.sin(),persistent=False)

        def forward(self, query, key, value, *, attn_mask, need_weights):
            require(query is key is value and not need_weights and attn_mask.dtype==torch.bool,
                    "Unexpected self-attention call or causal-mask type")
            b,n,c=query.shape
            f=torch.nn.functional
            packed=f.linear(query,self.in_proj_weight,self.in_proj_bias)
            q,k,v=(x.view(b,n,self.heads,self.head_width).transpose(1,2) for x in packed.chunk(3,dim=-1))
            q,k=(old.geometry(x,"silu2") for x in (q,k))
            if self.relative:
                indices=torch.arange(n,device=q.device)+self.offset-MIN
                cosine=self.cosine[indices].to(q.dtype)
                sine=self.sine[indices].to(q.dtype)
                q,k=(rotate(x,cosine,sine,torch) for x in (q,k))
            mask=torch.zeros_like(attn_mask,dtype=query.dtype).masked_fill_(attn_mask,-torch.inf)
            out=f.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                     dropout_p=self.dropout if self.training else 0.,scale=self.head_width**-.5)
            return self.out_proj(out.transpose(1,2).reshape(b,n,c)),None

    for block in net.blocks:
        block.attn=PairedAttention(block.attn)
    net.position=add_shift_table(net,torch) if arm=="additive" else torch.nn.Identity()
    return net


def set_offset(net, arm, delta):
    if arm=="additive":
        net.position.offset=delta
    else:
        for block in net.blocks:
            block.attn.offset=delta


def formula_fixture(old, cfg):
    torch=old.torch
    from kam.transformer.positional_controls import angles
    qpos=torch.tensor([0,7,21,47,79])
    kpos=torch.tensor([0,3,11,39,73])
    gen=torch.Generator().manual_seed(1846601)
    q=old.geometry(torch.randn(5,12,dtype=torch.float64,generator=gen),"silu2")
    k=old.geometry(torch.randn(5,12,dtype=torch.float64,generator=gen),"silu2")
    freq=torch.exp(torch.arange(0,12,2,dtype=torch.float64)*(-log(10000.)/12))
    delta=(kpos[None,:]-qpos[:,None]).double()[...,None]*freq
    rhs=(q[:,None]*rotate(k[None,:],delta.cos(),delta.sin(),torch)).sum(-1)/(12**.5)
    phase=angles(12,MIN,MAX)
    numeric={}
    for offset in cfg["data"]["test_offsets"]:
        q64=(qpos+offset).double()[:,None]*freq
        k64=(kpos+offset).double()[:,None]*freq
        q32,k32=phase[qpos+offset-MIN],phase[kpos+offset-MIN]
        lhs64=(rotate(q,q64.cos(),q64.sin(),torch) @ rotate(k,k64.cos(),k64.sin(),torch).T)/(12**.5)
        lhs32=(rotate(q.float(),q32.cos(),q32.sin(),torch) @
               rotate(k.float(),k32.cos(),k32.sin(),torch).T)/(12**.5)
        e64=float((lhs64-rhs).abs().max())
        e32=float((lhs32.double()-rhs).abs().max())
        require(e64<=cfg["fidelity"]["formula_fp64_max_error"] and e32<=cfg["fidelity"]["formula_fp32_max_error"],
                "Post-SiLU rotary/relative-score relation fails")
        numeric[str(offset)]={"fp64_max_error":e64,"fp32_max_error":e32,"scores":int(rhs.numel())}
    return numeric


def fixture(old, original, cfg):
    torch=old.torch
    fixture_old=old.fixture(original)
    seed=cfg["seeds"][0]
    data,_=combinations()
    a,_,_=generate(data,4,80,1846633,216993)
    x=torch.from_numpy(a).long()
    shift=x.clone()
    shift[:,36:] = (shift[:,36:]+3)%70
    net0=old.create(original,seed,"T4").double()
    net1=make_model(old,original,seed,"additive").double()
    generator=torch.Generator().manual_seed(1846689)
    logit0,logit1=net0(x),net1(x)
    grad=torch.randn(logit0.shape,dtype=torch.float64,generator=generator)
    (logit0*grad).sum().backward()
    (logit1*grad).sum().backward()
    diff,ng=old.compare_parameter_gradients(net0,net1)
    additive={"max_logit_error":old.compare(logit0,logit1),"max_grad_error":diff,"parameters_compared":ng}

    paired, causal, full_drift, mask_logs = {}, {}, {}, {}
    lower=torch.ones((80,80),dtype=torch.bool).triu(1)
    for seed in cfg["seeds"]:
        nets={arm:make_model(old,original,seed,arm).eval() for arm in cfg["arms"]}
        hashes={arm:old.init_hash(net) for arm,net in nets.items()}
        require(len(set(hashes.values()))==1 and all(
                sum(t.numel() for t in net.parameters())==63248 for net in nets.values()),"Initial tensors differ")
        paired[str(seed)]=hashes
        for arm,net in nets.items():
            masks=[]
            def verify(module, args):
                require(torch.equal(args[1],lower),"Inherited causal mask changed")
                masks.append(True)
            handles=[block.register_forward_pre_hook(verify) for block in net.blocks]
            with torch.inference_mode():
                for offset in cfg["data"]["test_offsets"]:
                    set_offset(net,arm,offset)
                    aa,bb=net(x),net(shift)
                    local=float((aa[:,:36]-bb[:,:36]).abs().max())
                    require(local<=1e-6,"Earlier logits respond to later tokens")
                    causal[f"{arm}-{seed}-{offset}"]=local
                    if arm=="rotary":
                        if offset==0:
                            anchor=aa
                        else:
                            error=float((aa-anchor).abs().max())
                            require(error<=cfg["fidelity"]["whole_model_shift_fp32_max_error"],
                                    "Whole-model precision fixture missed")
                            full_drift[f"{seed}-{offset}"]=error
            for handle in handles:
                handle.remove()
            require(len(masks)==12,"A causal-mask preflight call did not execute")
            mask_logs[f"{arm}-{seed}"]=len(masks)
    return {"upstream_stock_fixture":fixture_old["direct_fp64"],"additive_T4_fixture":additive,
            "initialization":paired,"relative_formula":formula_fixture(old,cfg),"causal_max_logits":causal,
            "rotary_full_logit_drifts":full_drift,"mask_calls":mask_logs,"runtime":old.runtime()}


def freeze(work,cfg,old,original):
    evidence=fixture(old,original,cfg)
    work.mkdir()
    known,novel=combinations()
    train=cfg["training"]
    arrays={}
    by_width={}
    def register(name,data,grid):
        require(name not in arrays,"Repeated data file")
        arrays[name]=save_panel(work,name,data,grid)
        width=data[0].shape[1]
        rows={row.tobytes() for row in data[0]}
        prior=by_width.setdefault(width,{})
        require(len(rows)==len(data[0]) and not any(rows & x for x in prior.values()),"Duplicate rows across splits")
        prior[name]=rows
    for seed in cfg["seeds"]:
        register(f"train-{seed}.npz",generate(known,train["steps"]*train["batch"],48,seed,train["split"]),known)
    for name,grid in (("dev",known),("known",known),("novel",novel)):
        info=cfg["data"][name]
        data=generate(grid,len(grid)*info["examples_per_delay"],info["width"],info["seed"],info["split"])
        register(f"{name}.npz",data,grid)
        if name!="dev":
            short=cropped(data)
            require(np.array_equal(short[0][:,1:],data[0][:,-47:]),"Short crop changed shared rows")
            register(f"{name}-short.npz",short,grid)
    write(work/"manifest.json",{"execution_sha256":digest(LOCK),"protocol_sha256":digest(PROTOCOL),
                "arrays":arrays,"fidelity":evidence,"split_overlap_zero":True,
                "held_delays":novel.tolist(),"fitted_delays":known.tolist(),"training_started":False})
    print(json.dumps({"gate":"passed","delays":novel.tolist(),"fidelity":evidence},sort_keys=True),flush=True)


def manifest(work,old):
    seal=read(work/"manifest.json")
    require(seal["execution_sha256"]==digest(LOCK) and seal["protocol_sha256"]==digest(PROTOCOL)
            and seal["fidelity"]["runtime"]==old.runtime() and seal["split_overlap_zero"],"Preflight/runtime receipt differs")
    return seal


def evaluation(net,arm,offset,data,torch):
    x,y,d=data
    set_offset(net,arm,offset)
    ids=torch.from_numpy(x).long()
    with torch.inference_mode():
        logit=torch.cat([net(rows)[:,-1] for rows in ids.split(64)])
        lp=logit[:,:8].log_softmax(-1).cpu().numpy()
    pred=lp.argmax(-1)
    return {"right":pred==y,"nll":-lp[np.arange(len(y)),y],
            "raw":logit.cpu().numpy(),"prediction":pred,"delays":d}


def fit(work,cfg,old,original,arm,seed):
    seal=manifest(work,old)
    torch=old.torch
    tr=cfg["training"]
    t=tr["steps"]
    raw=open_panel(work,f"train-{seed}.npz",seal)
    dev=open_panel(work,"dev.npz",seal)
    batch=tr["batch"]
    x=torch.from_numpy(raw[0]).long().reshape(t,batch,48)
    y=torch.from_numpy(raw[1]).long().reshape(t,batch)
    net=make_model(old,original,seed,arm).train()
    initial=old.init_hash(net)
    require(initial==seal["fidelity"]["initialization"][str(seed)][arm],"Initial identity differs")
    optim=torch.optim.AdamW(net.parameters(),lr=tr["lr"],weight_decay=tr["weight_decay"],
                           foreach=False,fused=False)
    fitdir=work/"fits"
    fitdir.mkdir(exist_ok=True)
    destination=fitdir/f"{arm}-{seed}"
    require(not destination.exists(),"Fit already sealed")
    start=time()
    with TemporaryDirectory(prefix=f".{arm}-{seed}-",dir=fitdir) as temp:
        out=Path(temp)
        trace={}
        wall,cpu,diagnostic=0.,0.,0.
        for step in range(t+1):
            if step in tr["checkpoints"]:
                db=perf_counter()
                state=out/f"{step}.pt"
                torch.save({"model":net.state_dict(),"optimizer":optim.state_dict(),"step":step,
                            "manifest_sha256":digest(work/"manifest.json")},state)
                net.eval()
                v=evaluation(net,arm,0,dev,torch)
                net.train()
                trace[str(step)]={"dev_accuracy":float(v["right"].mean()),"dev_nll":float(v["nll"].mean()),
                                  "checkpoint_sha256":digest(state),"train_wall_seconds":wall,"train_cpu_seconds":cpu}
                diagnostic+=perf_counter()-db
            if step<t:
                prior_wall,prior_cpu=perf_counter(),process_time()
                require(np.isfinite(old.update(net,optim,x[step],y[step])),"Nonfinite training")
                wall+=perf_counter()-prior_wall
                cpu+=process_time()-prior_cpu
        write(out/"receipt.json",{"arm":arm,"seed":seed,"initial_sha256":initial,"trace":trace,
               "manifest_sha256":digest(work/"manifest.json"),"train_sha256":seal["arrays"][f"train-{seed}.npz"]["archive_sha256"],
               "dev_io_seconds":diagnostic,"start_epoch":start,"end_epoch":time(),"test_opened":False})
        out.rename(destination)
    print("Sealed fit",arm,seed,flush=True)


def fit_receipts(work,cfg,seal):
    admitted={}
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            key=f"{arm}-{seed}"
            directory=work/"fits"/key
            receipt=directory/"receipt.json"
            r=read(receipt)
            require((r["arm"],r["seed"],r["manifest_sha256"],r["initial_sha256"],r["train_sha256"],r["test_opened"])
                == (arm,seed,digest(work/"manifest.json"),seal["fidelity"]["initialization"][str(seed)][arm],
                    seal["arrays"][f"train-{seed}.npz"]["archive_sha256"],False), "Fit receipt differs")
            require(set(r["trace"])==set(map(str,cfg["training"]["checkpoints"])) and
                    all(digest(directory/f"{age}.pt")==data["checkpoint_sha256"] for age,data in r["trace"].items()),
                    "A checkpoint hash or age differs")
            admitted[key]=digest(receipt)
    return admitted


def infer(work,cfg,old,original):
    seal=manifest(work,old)
    admitted=fit_receipts(work,cfg,seal)
    destination=work/"test"
    require(not destination.exists(),"Already evaluated")
    torch=old.torch
    test={name:open_panel(work,f"{name}.npz",seal) for name in ("known","novel","known-short","novel-short")}
    values,stability={},{}
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            net=make_model(old,original,seed,arm).eval()
            state=torch.load(work/"fits"/f"{arm}-{seed}"/"1024.pt",map_location="cpu",weights_only=True)
            require(state["step"]==cfg["training"]["steps"] and state["manifest_sha256"]==digest(work/"manifest.json"),
                    "Test model snapshot detached")
            net.load_state_dict(state["model"])
            for subset in ("known","novel"):
                name=f"{subset}:48:0"
                values[seed,arm,name]=evaluation(net,arm,0,test[f"{subset}-short"],torch)
                for offset in cfg["data"]["test_offsets"]:
                    name=f"{subset}:80:{offset}"
                    score=evaluation(net,arm,offset,test[subset],torch)
                    values[seed,arm,name]=score
                    if arm=="rotary" and offset!=0:
                        anchor=values[seed,arm,f"{subset}:80:0"]
                        stability[f"{seed}:{name}"]={"max_raw_fp32_error":float(np.max(np.abs(anchor["raw"]-score["raw"]))),
                            "different_predictions":int(np.count_nonzero(anchor["prediction"]!=score["prediction"])),
                            "compared_logit_elements":int(score["raw"].size)}
    aggregate=analysis(values,stability,cfg)
    destination.mkdir()
    write(destination/"fit-admission.json",admitted)
    write(destination/"aggregate.json",aggregate)


def analysis(values,stability,cfg):
    seeds=cfg["seeds"]
    rng=np.random.default_rng(cfg["statistics"]["paired_bootstrap_seed"])
    draws=cfg["statistics"]["paired_bootstrap_draws"]

    def accuracy(names,arm):
        return np.asarray([np.mean([values[seed,arm,name]["right"] for name in names],axis=0) for seed in seeds])

    def comparison(names):
        a,r=(accuracy(names,arm) for arm in cfg["arms"])
        d=r-a
        si=rng.integers(0,len(seeds),size=(draws,len(seeds)))
        ri=rng.integers(0,d.shape[1],size=(draws,d.shape[1]))
        distribution=d[si[:,:,None],ri[:,None,:]].mean((1,2))
        return {"additive":float(a.mean()),"rotary":float(r.mean()),"delta":float(d.mean()),
               "per_seed":d.mean(1).tolist(),"positive_seeds":int(np.count_nonzero(d.mean(1)>0)),
               "paired_95pct":np.quantile(distribution,[.025,.975]).tolist()}

    primary=comparison(("novel:80:193","novel:80:-241"))
    health=comparison(("known:48:0",))
    numerical=all(v["max_raw_fp32_error"]<=1e-4 and v["different_predictions"]==0 for v in stability.values())
    competent=min(health["additive"],health["rotary"])>=.30
    transfer=(competent and primary["delta"]>=.05 and primary["paired_95pct"][0]>0
              and primary["positive_seeds"]>=2 and primary["rotary"]>=.25 and health["paired_95pct"][0]>-.03)
    by_seed={}
    for (seed,arm,cell),v in values.items():
        delays={str(d):float(v["right"][v["delays"]==d].mean()) for d in sorted(set(v["delays"]))}
        by_seed.setdefault(str(seed),{}).setdefault(arm,{})[cell]={
            "accuracy":float(v["right"].mean()),"nll":float(v["nll"].mean()),"per_delay_accuracy":delays}
    controls={name:comparison((name,)) for name in sorted(next(iter(by_seed.values()))["additive"])}
    return {"primary":primary,"known_short_control":health,"registered_capability_floor":competent,
           "registered_transfer_gate":transfer,"registered_numerical_gate":numerical,
           "registered_combined_pass":transfer and numerical,"rotary_shift_numerics":stability,
           "all_paired_controls":controls,"seed_level_accuracy_nll":by_seed}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","fit","infer"))
    parser.add_argument("--geometry",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--arm",choices=("additive","rotary"))
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    cfg,old,original=sources(args.geometry)
    if args.phase=="freeze":
        freeze(args.work,cfg,old,original)
    elif args.phase=="fit":
        require(args.arm in cfg["arms"] and args.seed in cfg["seeds"],"Fit needs a registered arm/seed")
        fit(args.work,cfg,old,original,args.arm,args.seed)
    else:
        infer(args.work,cfg,old,original)


if __name__=="__main__":
    main()

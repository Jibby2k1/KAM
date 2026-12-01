"""Fixed-weight, two-stage behavioral lag profiles on matched synthetic bodies."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"
EXECUTION = ROOT / "execution-lock.json"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def banks(plan, stage):
    d = plan["data"]
    spec=d[stage]
    rng = np.random.default_rng(np.random.SeedSequence([d["rng_domain"],spec["seed"],spec["stream"],46]))
    x = rng.integers(0,8,size=(d["bodies_per_bank"],d["content_width"]),dtype=np.uint8)
    x[:,0]=d["marker"]
    return x


def config(parent):
    plan=read(PROTOCOL)
    require(digest(ROOT/"DESIGN.md")==plan["design_sha256"] and read(EXECUTION)=={
        "code_sha256":digest(Path(__file__)), "protocol_sha256":digest(PROTOCOL)}, "Frozen protocol differs")
    require(all(digest(parent/key)==pin for key,pin in plan["parent_sha256"].items()), "Parent source receipt differs")
    return plan


def lag_grid(plan):
    start,stop=plan["data"]["lags"]
    grid=np.arange(start,stop+1,dtype=np.int64)
    novel=np.isin(grid,plan["data"]["novel_delays"])
    require(len(grid)==32 and np.count_nonzero(~novel)==plan["data"]["familiar_delays"],
            "Candidate lag grid differs")
    return grid,novel


def model_keys(plan):
    p=plan["arm_scope"]
    return [(arm,seed) for arm in (p["primary"],p["descriptive"]) for seed in p["seeds"]]


def snapshots(parent,plan):
    base=parent/"locked-v1"
    admission=read(base/"test"/"fit-admission.json")
    pins={}
    for arm,seed in model_keys(plan):
        key=f"{arm}-{seed}"
        folder=base/"fits"/key
        source=folder/"receipt.json"
        current=read(source)
        require(current["arm"]==arm and current["seed"]==seed and not current["test_opened"]
                and digest(source)==admission[key], "Unsealed checkpoint source")
        age=str(plan["arm_scope"]["snapshot"])
        hash_value=digest(folder/f"{age}.pt")
        require(hash_value==current["trace"][age]["checkpoint_sha256"], "Checkpoint hash differs before forward")
        pins[key]={"checkpoint_sha256":hash_value,"prior_fit_receipt_sha256":admission[key]}
    return pins


def old_body_sets(parent):
    root=parent/"locked-v1"
    lock=read(root/"manifest.json")
    histories={}
    for archive,pin in lock["arrays"].items():
        p=root/archive
        require(digest(p)==pin["archive_sha256"],"Earlier materialized array differs")
        with np.load(p,allow_pickle=False) as all_arrays:
            x=all_arrays["x"]
        if x.shape[1]==80:
            x=x[:,-48:].copy()
            x[:,0]=65
        require(x.shape[1]==48 and np.all(x[:,0]==65),"Earlier short context geometry differs")
        histories[archive]={row.tobytes() for row in x[:,:46]}
    return histories


def freeze(parent,work,plan):
    earlier=old_body_sets(parent)
    frozen={stage:banks(plan,stage) for stage in ("calibration","confirmation")}
    known={stage:{row.tobytes() for row in x} for stage,x in frozen.items()}
    require(known["calibration"].isdisjoint(known["confirmation"]), "Calibration bodies overlap confirmation")
    require(all(len(x)==plan["data"]["bodies_per_bank"] for x in known.values()),"Within-bank duplicate body")
    overlaps={stage:{prior:len(rows & earlier_rows) for prior,earlier_rows in earlier.items()}
              for stage,rows in known.items()}
    require(all(v==0 for stage in overlaps.values() for v in stage.values()),"Reused earlier body")
    lags,novel=lag_grid(plan)
    require(np.all(47-lags>0) and np.all(47-lags<46),"Lag touches marker/query")
    full=np.concatenate([apply_code(frozen["calibration"][:1],int(delay)) for delay in lags])
    require(len({row[-2:].tobytes() for row in full})==32 and
            all(np.array_equal(row[:46],frozen["calibration"][0]) for row in full),
            "Combinations change the body or alias")
    pins=snapshots(parent,plan)
    work.mkdir(mode=0o700)
    arrays={}
    for stage,rows in frozen.items():
        path=work/f"{stage}.npy"
        with path.open("xb") as stream:
            np.save(stream,rows,allow_pickle=False)
        arrays[stage]={"file_sha256":digest(path),"body_sha256":sha256(rows.tobytes()).hexdigest(),
                       "shape":list(rows.shape)}
    write(work/"input-seal.json",{
        "execution_sha256":digest(EXECUTION),"numpy":np.__version__,"arrays":arrays,"checkpoint_origins":pins,
        "candidate_lags":lags.tolist(),"known_lags":lags[~novel].tolist(),"withheld_lags":lags[novel].tolist(),
        "previous_body_exact_overlaps":overlaps,"phase_body_overlap":0,"model_forwards":0})
    print("Sealed both independent body banks, the common candidate grid and six weights without any model forward.",
          flush=True)


def apply_code(body, delay):
    h,l=divmod(delay-4,8)
    codes=np.broadcast_to(np.asarray([40+h,48+l],dtype=np.uint8),(len(body),2))
    return np.concatenate((body,codes),axis=1)


def phase_body(work,stage,permit):
    path=work/f"{stage}.npy"
    require(digest(path)==permit["arrays"][stage]["file_sha256"],"Body archive differs")
    rows=np.load(path,allow_pickle=False)
    require(list(rows.shape)==permit["arrays"][stage]["shape"]
            and sha256(rows.tobytes()).hexdigest()==permit["arrays"][stage]["body_sha256"],
            "Body tokens differ from seal")
    return rows


def upstream(parent,geometry):
    loader=importlib.util.spec_from_file_location("frozen_rotary_copy",parent/"rotary_copy.py")
    module=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    previous,old,original=module.sources(geometry)
    require(old.runtime()["torch_threads"]==old.runtime()["interop_threads"]==1,"CPU thread cap differs")
    return module,old,original


def find_input(work,parent,plan):
    p=read(work/"input-seal.json")
    require(p["execution_sha256"]==digest(EXECUTION) and p["numpy"]==np.__version__
            and p["model_forwards"]==0 and snapshots(parent,plan)==p["checkpoint_origins"],"Input seal differs")
    return p


def evaluate_code_bank(net,x,grid,torch,batch):
    require(len(x)%batch==0,"Unequal inference batch")
    ac=[]
    with torch.inference_mode():
        for delay in grid:
            raw=apply_code(x,int(delay))
            require(np.array_equal(raw[:,:46],x),"Input body changed according to the code")
            b=torch.from_numpy(raw).long()
            results=[net(chunk)[:,-1,:8].softmax(-1).cpu().numpy() for chunk in b.split(batch)]
            ac.append(np.concatenate(results,axis=0))
    probs=np.stack(ac,axis=0)
    require(probs.shape==(32,len(x),8) and np.isfinite(probs).all(),"Unexpected likelihood matrix")
    history=x[:,47-grid]
    coupling=probs[np.arange(32)[:,None,None],np.arange(len(x))[None,:,None],history[None,:,:]]
    right=(probs.argmax(axis=2)==history.T)
    return np.ascontiguousarray(coupling,dtype=np.float64) - .125,right


def evaluate_all(parent,geometry,plan,phase,body,pins):
    runner,old,original=upstream(parent,geometry)
    torch=old.torch
    grid,_=lag_grid(plan)
    data={}
    load=os.getloadavg()
    wall,cpu=perf_counter(),process_time()
    for arm,seed in model_keys(plan):
        name=f"{arm}-{seed}"
        model=runner.make_model(old,original,seed,arm).eval()
        folder=parent/"locked-v1"/"fits"/name
        checkpoint=folder/f"{plan['arm_scope']['snapshot']}.pt"
        require(digest(checkpoint)==pins[name]["checkpoint_sha256"],"Model checksum differs")
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        require(state["step"]==plan["arm_scope"]["snapshot"] and
                state["manifest_sha256"]==plan["parent_sha256"]["locked-v1/manifest.json"],"Snapshot identity differs")
        model.load_state_dict(state["model"])
        before=old.init_hash(model)
        runner.set_offset(model,arm,0)
        coupling,right=evaluate_code_bank(model,body,grid,torch,plan["execution"]["batch"])
        require(old.init_hash(model)==before,"Fixed scoring changed model parameters")
        data[name]={"coupling":coupling,"right":right}
        print(f"{phase} closed {name}",flush=True)
    calls,tokens=6*32*(len(body)//plan["execution"]["batch"]),6*32*len(body)*48
    require(calls==plan["execution"]["expected_scoring_calls_per_bank"]
            and tokens==plan["execution"]["expected_token_visits_per_bank"],"Realized scoring count differs")
    return data,{"wall_seconds":perf_counter()-wall,"process_cpu_seconds":process_time()-cpu,
                 "load_start":load,"load_end":os.getloadavg(),"calls":calls,"token_visits":tokens,
                 "workers":1,"runtime":old.runtime()}


def choose(profiles,plan):
    grid,novel=lag_grid(plan)
    fitted=np.flatnonzero(~novel)
    rivals={}
    for name, means in profiles.items():
        means=np.asarray(means,dtype=np.float64)
        require(means.shape==(32,32) and np.isfinite(means).all(),"Malformed calibration profile")
        r={}
        for i,lag in enumerate(grid):
            allowed=np.flatnonzero(np.arange(32)!=i)
            other=allowed[np.argmax(means[i,allowed])]
            known=(fitted[np.argmax(means[i,fitted])] if novel[i] else None)
            r[str(lag)]={"wrong_delay":int(grid[other]),
                         "known_delay":int(grid[known]) if known is not None else None}
        rivals[name]=r
    return rivals


def calibrate(parent,geometry,work,plan):
    permit=find_input(work,parent,plan)
    out=work/"calibration"
    require(not out.exists() and not (work/"confirmation").exists(),"Select in an unopened work directory")
    body=phase_body(work,"calibration",permit)
    observed,timing=evaluate_all(parent,geometry,plan,"calibration",body,permit["checkpoint_origins"])
    means={name:v["coupling"].mean(1).tolist() for name,v in observed.items()}
    rivals=choose(means,plan)
    with TemporaryDirectory(prefix=".selection-",dir=work) as temp:
        directory=Path(temp)
        profile=directory/"lag-means.json"
        choices=directory/"rivals.json"
        write(profile,means)
        write(choices,rivals)
        write(directory/"selection-seal.json",{
            "execution_sha256":digest(EXECUTION),"input_seal_sha256":digest(work/"input-seal.json"),
            "calibration_archive_sha256":permit["arrays"]["calibration"]["file_sha256"],
            "profile_sha256":digest(profile),"rivals_sha256":digest(choices),
            "confirmation_forwards":0,"timing":timing})
        directory.rename(out)
    print("Sealed calibration profiles and all rivals. Confirmation remains unopened.",flush=True)


def metrics(data,rivals,plan):
    grid,novel=lag_grid(plan)
    candidate=np.arange(32)
    known_codes=np.flatnonzero(~novel)
    novel_codes=np.flatnonzero(novel)
    by_seed={}
    mean_profiles={}
    for key,values in data.items():
        coupling=values["coupling"]
        known_wrong=np.asarray([rivals[key][str(grid[i])]["wrong_delay"]-4 for i in known_codes])
        novel_wrong=np.asarray([rivals[key][str(grid[i])]["wrong_delay"]-4 for i in novel_codes])
        seen=np.asarray([rivals[key][str(grid[i])]["known_delay"]-4 for i in novel_codes])
        target=coupling[candidate,:,candidate]
        kr=target[known_codes].mean(0)
        kw=coupling[known_codes,:,known_wrong].mean(0)
        nr=target[novel_codes].mean(0)
        nw=coupling[novel_codes,:,novel_wrong].mean(0)
        ns=coupling[novel_codes,:,seen].mean(0)
        by_seed[key]={"known_accuracy": values["right"][known_codes].mean(0),
                      "novel_accuracy": values["right"][novel_codes].mean(0),
                      "known_requested":kr,"known_wrong":kw,"known_requested_minus_wrong":kr-kw,
                      "novel_requested":nr,"novel_wrong":nw,"novel_known_rival":ns,
                      "novel_known_rival_minus_requested":ns-nr,"novel_requested_minus_wrong":nr-nw}
        mean_profiles[key]=coupling.mean(1).tolist()
    cfg=plan["confirmation"]
    seeds=plan["arm_scope"]["seeds"]
    n=plan["data"]["bodies_per_bank"]
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    iseed=rng.integers(0,len(seeds),size=(cfg["draws"],len(seeds)))
    ibody=rng.integers(0,n,size=(cfg["draws"],n))
    result={}
    for arm in (plan["arm_scope"]["primary"],plan["arm_scope"]["descriptive"]):
        details={}
        for label in next(iter(by_seed.values())):
            a=np.stack([by_seed[f"{arm}-{seed}"][label] for seed in seeds])
            require(a.shape==(len(seeds),n),"Paired analysis lost body or seed identity")
            draw=np.concatenate([a[s[:, :, None],b[:,None,:]].mean((1,2))
                              for s,b in zip(np.array_split(iseed,32),np.array_split(ibody,32),strict=True)])
            seed_values=a.mean(1)
            details[label]={"mean":float(a.mean()),"per_seed":seed_values.tolist(),
                            "paired_95pct":np.quantile(draw,[.025,.975]).tolist(),
                            "positive_seeds":int(np.count_nonzero(seed_values>0))}
        def positive(label):
            x=details[label]
            return x["mean"]>=cfg["minimum_gap"] and x["paired_95pct"][0]>0
        competent=details["known_accuracy"]["mean"]>=cfg["minimum_known_accuracy"] and positive("known_requested_minus_wrong")
        gap_f, gap_c=("novel_known_rival_minus_requested","novel_requested_minus_wrong")
        fallback=(competent and details["novel_known_rival"]["mean"]>=cfg["minimum_coupling"]
                  and positive(gap_f) and details[gap_f]["positive_seeds"]>=cfg["minimum_positive_seeds"])
        exact=(competent and details["novel_requested"]["mean"]>=cfg["minimum_coupling"]
              and positive(gap_c) and details[gap_c]["positive_seeds"]>=cfg["minimum_positive_seeds"])
        status="known-lag-fallback" if fallback and not exact else "compositional-address" if exact and not fallback else "unresolved"
        result[arm]={"metrics":details,"known_competence":competent,"known_lag_fallback":fallback,
                     "compositional_address":exact,"status":status}
    return result,mean_profiles


def confirm(parent,geometry,work,plan):
    permit=find_input(work,parent,plan)
    selected=work/"calibration"
    profile,choices=(selected/n for n in ("lag-means.json","rivals.json"))
    seal_path=selected/"selection-seal.json"
    seal=read(seal_path)
    require(seal["input_seal_sha256"]==digest(work/"input-seal.json") and
            seal["execution_sha256"]==digest(EXECUTION) and
            seal["calibration_archive_sha256"]==permit["arrays"]["calibration"]["file_sha256"] and
            seal["profile_sha256"]==digest(profile) and seal["rivals_sha256"]==digest(choices) and
            seal["confirmation_forwards"]==0,"Confirmation's calibration predecessor is unsealed")
    rivals=read(choices)
    expected=choose(read(profile),plan)
    require(expected==rivals,"Selections do not come from the calibration profiles")
    target=work/"confirmation"
    require(not target.exists(),"Confirmation already scored")
    body=phase_body(work,"confirmation",permit)
    data,timing=evaluate_all(parent,geometry,plan,"confirmation",body,permit["checkpoint_origins"])
    aggregate,profiles=metrics(data,rivals,plan)
    with TemporaryDirectory(prefix=".confirmed-",dir=work) as temp:
        directory=Path(temp)
        profile_out=directory/"lag-means.json"
        write(profile_out,profiles)
        write(directory/"result.json",{
            "execution_sha256":digest(EXECUTION),"input_seal_sha256":digest(work/"input-seal.json"),
            "selection_seal_sha256":digest(seal_path),"rival_sha256":digest(choices),
            "confirmation_profile_sha256":digest(profile_out),"confirmation_archive_sha256":permit["arrays"]["confirmation"]["file_sha256"],
            "primary_arm":plan["arm_scope"]["primary"],"arms":aggregate,"timing":timing,"new_fits":0})
        directory.rename(target)
    print(aggregate[plan["arm_scope"]["primary"]]["status"],flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","calibrate","confirm"))
    for key in ("parent","geometry","work"):
        p.add_argument(f"--{key}",type=Path,required=True)
    args=p.parse_args()
    plan=config(args.parent)
    if args.phase=="freeze":
        freeze(args.parent,args.work,plan)
    elif args.phase=="calibrate":
        calibrate(args.parent,args.geometry,args.work,plan)
    else:
        confirm(args.parent,args.geometry,args.work,plan)


if __name__=="__main__":
    main()

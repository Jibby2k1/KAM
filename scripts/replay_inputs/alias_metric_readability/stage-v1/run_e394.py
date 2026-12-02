"""Owner workflow for E394. Prior held roots are never accepted arguments."""
import argparse
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
STUDY="kam-e394-position-normalized-alias-matching-v1"
PROSPECTIVE="bca1b6eef8067c9b626b61d13ee8336abad58ae3379ddf0d11b7b42a5ffbd179"
E377_STAGE="f7e6ee3081c55fb06d28f60367937318c26de5d90d7881a9f0d5189b62758891"
E377_SOURCE="2d51b6fd7956fcb1d0c3e5e7a4bc6658b70ff854991cba5415aadf2a6677368b"
E377_CANARY="69f36c61988a4a3c7cdec9a04d42e7e6a7802902306471f35e516c8798ac9b1a"
OWNER_AUTH="d4221a4cfe581cf7e3e69b564f2f7aba81fc18b5209d9557e5a976313f061797"
STATE_FIELDS={"q_mean":(8,),"k_mean":(8,),"q_transform":(8,8),"k_transform":(8,8),
              "U":(8,8),"V":(8,8),"singular":(8,)}


def boot(a):
    from hashlib import sha256
    b=a.e377_stage.resolve()
    def exact(path,pin):
        return path.is_file() and not path.is_symlink() and sha256(path.read_bytes()).hexdigest()==pin
    if not exact(b/"E377_STAGE.sha256",E377_STAGE):
        raise ValueError("E394_parent_manifest_changed")
    for line in (b/"E377_STAGE.sha256").read_text().splitlines():
        pin,name=line.split(maxsplit=1)
        path=b/name
        if not path.resolve().is_relative_to(b) or not exact(path,pin):
            raise ValueError("E394_parent_manifest_file_changed")
    sys.path.insert(0,str(b))
    import run_e377 as parent
    if Path(parent.__file__).resolve()!=b/"run_e377.py":
        raise ValueError("E394_inherited_import_shadowed")
    files=parent.verify_tree(HERE,"E394_STAGE.sha256",a.pin)
    parent.verify_file(HERE/"PROSPECTIVE_E394.md",PROSPECTIVE)
    if files!={"PROSPECTIVE_E394.md","source_e394.py","metric_e394.py","grade_e394.py","fixture_e394.py",
               "run_e394.py","launch_e394.sh","e394_phase.sbatch"}:
        raise ValueError("E394_stage_exact_closure")
    inherited=SimpleNamespace(**vars(a))
    inherited.stage_pin=E377_STAGE
    inherited.source=a.e377_source
    inherited.source_pin=E377_SOURCE
    inherited.canary=a.e377_canary
    inherited.canary_pin=E377_CANARY
    root,env,context=parent.ancestry(inherited)
    dev=parent.validate_source(inherited,root,env)
    oldcanary=parent.validate_canary(inherited,root,env)
    if parent.roster_receipt(inherited,root,env,context)["authority_roster_sha256"]!=OWNER_AUTH:
        raise ValueError("E394_exact_original_checkpoint_authority_changed")
    _,roster=root.prior_authority(inherited,env)
    metadata={"study":STUDY,"stage_sha256":a.pin,"prospective_sha256":PROSPECTIVE,
              "E377_development_source_sha256":E377_SOURCE,"E377_generated_canary_sha256":E377_CANARY,
              "original_checkpoint_authority_sha256":OWNER_AUTH}
    return SimpleNamespace(a=a,meta=metadata,parent=parent,root=root,env=env,inherited=inherited,
                           old_source=dev,old_canary=oldcanary,roster=roster)


def write_npz(path,arrays):
    import os
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as f:
        np.savez(f,**arrays)
        f.flush()
        os.fsync(f.fileno())


def packed_state(states):
    return {f"{kind}/{name}":v for kind,state in states.items() for name,v in state.items()}


def load_npz(ctx,path,pin,limit):
    from source_e377 import require
    ctx.root.own_file(path)
    require(0<path.stat().st_size<=limit,"E394_private_file_size_cap")
    ctx.parent.verify_file(path,pin)
    with np.load(path,allow_pickle=False) as p:
        require(len(p.files)==len(set(p.files)),"E394_duplicate_private_array_columns")
        return {k:p[k] for k in p.files}


def check_source(ctx,phase):
    from source_e394 import DEV,HELD,SIZE
    from source_e377 import require
    if phase=="dev":
        folder,pin=ctx.a.source_dev,ctx.a.source_dev_pin
        roles=DEV
    else:
        folder,pin=ctx.a.source_held,ctx.a.source_held_pin
        roles=HELD
    receipt=ctx.parent.read(folder/"source.safe.json",pin)
    require(receipt["phase"]==phase and receipt["status"]=="E394_exact_generated_source_admitted"
            and all(receipt[k]==v for k,v in ctx.meta.items())
            and set(receipt["roles"])==set(roles)
            and all(receipt["roles"][r]["base_contexts"]==SIZE[r] and receipt["roles"][r]["B64"]==SIZE[r]//4 for r in roles)
            and receipt["reader_and_scorer_physically_separate"] is True
            and receipt["E301_E322_old_held_or_E377_final_read_or_recreated"] is False
            and all(v==0 for r in receipt["previous_intersections"].values() for v in r.values())
            and all(v==0 for v in receipt["within_phase_intersections"].values())
            and (phase=="dev" or receipt["frozen_fit_release_sha256"]==ctx.a.release_pin),
            "E394_fixed_source_role_pin_or_geometry")
    return receipt


def project_source(ctx,phase):
    from development_e377 import source_role
    from source_e377 import row_digests
    from source_e394 import DEV,project,reader

    prior={f"E377_{name}":row_digests(source_role(ctx.a.e377_source,ctx.old_source,name)[0])
           for name in ("probe_fit","calibration")}
    bindings=dict(ctx.meta)
    if phase=="held":
        release=check_release(ctx)
        dev=check_source(ctx,"dev")
        verify_all_fits(ctx,release)
        prior.update({f"E394_{name}":row_digests(reader(ctx.a.source_dev,dev,name)) for name in DEV})
        bindings["frozen_fit_release_sha256"]=ctx.a.release_pin
    project(ctx.a.output,phase,bindings,prior)


def cuda(ctx):
    import torch
    from source_e377 import require
    old=ctx.env.cfg.old
    runtime=old.runtime(ctx.env.p,"cuda")
    require(runtime==ctx.old_canary["runtime"],"E394_original_cuda_runtime_changed")
    torch.cuda.reset_peak_memory_stats()
    return old,runtime


def generated_canary(ctx):
    from capture_e377 import bits_equal,capture,stock_output
    from development_e377 import capture_panel
    from fixture_e394 import fixture
    from metric_e394 import fit_states,native_no_phase,phase_buffers,raw_equal,score_role,validate_operands
    from probe_e377 import target_classes
    from source_e377 import require,write_json
    from source_e394 import cohort,dictionaries,pair_roster

    old,runtime=cuda(ctx)
    start=monotonic()
    check=fixture()
    pool=pair_roster()["fit"]
    q=cohort("fit",pool[:2],394203)
    c=cohort("calibration",pool[2:4],394211)
    left,right=dictionaries(c,394223)
    audits={}
    per_B64=[]
    for arm in ctx.root.FAMILIES:
        model=old.make(ctx.env.p,ctx.root.SEEDS[0],arm,"cuda").eval().requires_grad_(False)
        baseline=ctx.env.base.parameter_pin(model)
        x=old.tensor(q.reader_batch(0),"cuda")
        require(bits_equal(stock_output(old,model,x),capture(old,ctx.env.base,model,x).output),
                "E394_generated_stock_vs_capture_parity")
        phases=phase_buffers(model)
        lanes={k:capture_panel(old,ctx.env.base,model,d.wire,"cuda")[0]
               for k,d in (("fit",q),("calibration",c),("left",left),("right",right))}
        for lane in lanes.values():
            validate_operands(lane)
        require(all(raw_equal(lanes["calibration"][i][1],lanes["left"][i][1])
                    and raw_equal(lanes["left"][i][1],lanes["right"][i][1]) for i in range(2)),
                "E394_generated_gloss_shifts_earlier_native_keys")
        states,select=fit_states({k:native_no_phase(lanes[k],phases) for k in ("fit","calibration")},
                            {"fit":target_classes(q.target),"calibration":target_classes(c.target)})
        scores=score_role(lanes["left"],phases,states,select,"gloss")
        require(all(np.isfinite(v).all() for v in scores.values()) and ctx.env.base.parameter_pin(model)==baseline,
                "E394_generated_matching_nonfinite_or_weight_drift")
        times=[]
        for _ in range(3):
            _,m=old.measure("cuda",lambda:capture_panel(old,ctx.env.base,model,q.wire,"cuda"))
            require(ctx.root.measured_clock(m),"E394_warm_physical_value")
            times.append(m["wall_seconds"]/q.batches)
        per_B64.extend(times)
        audits[arm]={"stock_capture_raw_exact":True,"earlier_glossary_keys_raw_exact":True,
                    "all_fixed_methods_finite":True,"unchanged_initializer":True,"warm_per_B64_wall_s":times}
    memory=old.peak("cuda")
    projected=144*max(per_B64)+40
    require(ctx.root.memory_ok(memory) and projected<=360 and monotonic()-start<=500,
            "E394_predeclared_resource_admission_miss")
    write_json(ctx.a.output,{**ctx.meta,"status":"E394_generated_physical_canary_passed","runtime":runtime,
                            "all_four_generated_lanes":audits,"exact_fixture":check,"memory":memory,
                            "projected_144_B64_wall_s":projected,"generated_model_weights_only":True,
                            "older_held_and_E394_production_held_opened":False})


def check_canary(ctx):
    from source_e377 import require
    rc=ctx.parent.read(ctx.a.canary,ctx.a.canary_pin)
    require(rc["status"]=="E394_generated_physical_canary_passed" and all(rc[k]==v for k,v in ctx.meta.items())
            and set(rc["all_four_generated_lanes"])==set(ctx.root.FAMILIES)
            and rc["generated_model_weights_only"] is True and rc["older_held_and_E394_production_held_opened"] is False
            and rc["runtime"]==ctx.old_canary["runtime"] and ctx.root.memory_ok(rc["memory"])
            and 0<rc["projected_144_B64_wall_s"]<=360,"E394_source_did_not_earn_physical_canary")
    return rc


def identity(ctx,i):
    from source_e377 import require
    require(type(i) is int and 0<=i<20,"E394_bad_original_frozen_fit_cell")
    r=ctx.roster[i]
    return {"cell":i,"seed":r["seed"],"family":r["family"],
            "original_tensor_sha256":r["final_tensor_sha256"],"original_checkpoint_sha256":r["final_file_sha256"]}


def run_fit(ctx):
    from development_e377 import capture_panel
    from metric_e394 import fit_states,native_no_phase,phase_buffers,validate_operands
    from probe_e377 import target_classes
    from source_e377 import require,write_json
    from source_e394 import DEV,reader,truth

    a=ctx.a
    check_canary(ctx)
    dev=check_source(ctx,"dev")
    id=identity(ctx,a.cell)
    old,runtime=cuda(ctx)
    start=monotonic()
    model=ctx.root.load_parent(ctx.env,ctx.inherited,ctx.roster[a.cell])
    phase=phase_buffers(model)
    blind={r:capture_panel(old,ctx.env.base,model,reader(a.source_dev,dev,r),"cuda")[0] for r in DEV}
    for l in blind.values():
        validate_operands(l)
    inputs={r:native_no_phase(l,phase) for r,l in blind.items()}
    labels={r:target_classes(truth(a.source_dev,dev,r)["target"]) for r in DEV}
    states,selection=fit_states(inputs,labels)
    require(ctx.env.base.parameter_pin(model)==id["original_tensor_sha256"]
            and ctx.root.memory_ok(old.peak("cuda")) and monotonic()-start<500,
            "E394_frozen_models_and_fit_clock_cap")
    a.output.mkdir(mode=0o700)
    file=a.output/"states.npz"
    write_npz(file,packed_state(states))
    write_json(a.output/"fit.safe.json",{**ctx.meta,**id,"status":"complete_frozen_metric_fit",
               "runtime":runtime,"generated_canary_sha256":a.canary_pin,"source_dev_sha256":a.source_dev_pin,
               "state_bytes_sha256":ctx.parent.file_pin(file),"selection":selection,
               "B64_fit_calibration_forwards":72,"held_inputs_or_labels_read":False,
               "unchanged_parent_tensors":True,"wall_s":monotonic()-start,"memory":old.peak("cuda")})


def verify_fit(ctx,i,expected=None):
    from metric_e394 import ALIGN,RANKS
    from source_e377 import require
    a=ctx.a
    loc=a.fits_grid/f"cell-{i:02d}"
    f=loc/"fit.safe.json"
    ctx.root.own_file(f)
    pin=ctx.parent.file_pin(f)
    require(expected is None or expected==pin,"E394_fitted_receipt_drift_after_held_release")
    s=ctx.parent.read(f,pin)
    require(s["status"]=="complete_frozen_metric_fit" and all(s[k]==v for k,v in {**ctx.meta,**identity(ctx,i)}.items())
            and s["runtime"]==ctx.old_canary["runtime"] and s["generated_canary_sha256"]==a.canary_pin
            and s["source_dev_sha256"]==a.source_dev_pin and s["B64_fit_calibration_forwards"]==72
            and s["held_inputs_or_labels_read"] is False and s["unchanged_parent_tensors"] is True
            and set(s["selection"])==set(ALIGN) and ctx.root.memory_ok(s["memory"]),
            "E394_ineligible_frozen_metric_fit_receipt")
    raw=load_npz(ctx,loc/"states.npz",s["state_bytes_sha256"],65536)
    require(set(raw)=={f"{k}/{f}" for k in ALIGN for f in STATE_FIELDS}
            and all(raw[f"{k}/{f}"].shape==sh and raw[f"{k}/{f}"].dtype==np.float64
                    and np.isfinite(raw[f"{k}/{f}"]).all() for k in ALIGN for f,sh in STATE_FIELDS.items()),
            "E394_private_frozen_fit_state_shapes")
    states={k:{f:raw[f"{k}/{f}"] for f in STATE_FIELDS} for k in ALIGN}
    for k in ALIGN:
        selected=s["selection"][k]
        values=selected["calibration_nll"]
        require(selected["rank_grid"]==list(RANKS) and len(values)==3 and np.isfinite(values).all()
                and selected["rank"]==RANKS[min(range(3),key=lambda j:(values[j],RANKS[j]))]
                and selected["signed_fit_covariance_singular_values"]==states[k]["singular"].tolist(),
                "E394_registered_rank_selection_drift")
    return pin,states,s["selection"]


def verify_all_fits(ctx,expected=None):
    from source_e377 import require
    require({p.name for p in ctx.a.fits_grid.iterdir()}=={f"cell-{i:02d}" for i in range(20)},
            "E394_incomplete_20_frozen_metric_fits")
    return [verify_fit(ctx,i,None if expected is None else expected["fit_receipt_sha256"][i])[0] for i in range(20)]


def issue_release(ctx):
    from source_e377 import write_json

    check_canary(ctx)
    check_source(ctx,"dev")
    pins=verify_all_fits(ctx)
    write_json(ctx.a.output,{**ctx.meta,"status":"E394_probes_sealed_before_held_source",
               "canary_sha256":ctx.a.canary_pin,"source_dev_sha256":ctx.a.source_dev_pin,
               "fit_receipt_sha256":pins,"valid_cells":20,"older_held_opened_or_authorized":False,
               "allows_only_E394_registered_generated_literal_and_glossary":True})


def check_release(ctx):
    from source_e377 import require
    f=ctx.a.release
    ctx.root.own_file(f)
    rc=ctx.parent.read(f,ctx.a.release_pin)
    require(rc["status"]=="E394_probes_sealed_before_held_source" and all(rc[k]==v for k,v in ctx.meta.items())
            and rc["canary_sha256"]==ctx.a.canary_pin and rc["source_dev_sha256"]==ctx.a.source_dev_pin
            and rc["valid_cells"]==len(set(rc["fit_receipt_sha256"]))==20
            and rc["allows_only_E394_registered_generated_literal_and_glossary"] is True
            and rc["older_held_opened_or_authorized"] is False,
            "E394_separate_held_source_authority_missing")
    return rc


def infer(ctx):
    from development_e377 import capture_panel
    from metric_e394 import phase_buffers,raw_equal,score_role
    from source_e377 import require,write_json
    from source_e394 import GLOSS_ROLES,HELD,reader

    a=ctx.a
    check_canary(ctx)
    rc=check_release(ctx)
    source=check_source(ctx,"held")
    id=identity(ctx,a.cell)
    pin,states,selections=verify_fit(ctx,a.cell,rc["fit_receipt_sha256"][a.cell])
    old,runtime=cuda(ctx)
    start=monotonic()
    model=ctx.root.load_parent(ctx.env,ctx.inherited,ctx.roster[a.cell])
    phase=phase_buffers(model)
    out={}
    early=None
    for r in HELD:
        l,_=capture_panel(old,ctx.env.base,model,reader(a.source_held,source,r),"cuda")
        out.update({f"{r}/{k}":v for k,v in score_role(l,phase,states,selections,
                   "gloss" if r in GLOSS_ROLES else r).items()})
        if r==GLOSS_ROLES[0]:
            early=[k for _,k in l]
        if r==GLOSS_ROLES[1]:
            require(early is not None and all(raw_equal(x,k) for x,(_,k) in zip(early,l,strict=True)),
                    "E394_future_dictionary_edit_changed_native_bit_key")
    require(ctx.env.base.parameter_pin(model)==id["original_tensor_sha256"]
            and ctx.root.memory_ok(old.peak("cuda")) and monotonic()-start<500,
            "E394_held_resource_or_parent_changed")
    a.output.mkdir(mode=0o700)
    f=a.output/"blind.npz"
    write_npz(f,out)
    write_json(a.output/"sealed.safe.json",{**ctx.meta,**id,"status":"E394_held_blind_scores_sealed",
               "runtime":runtime,"generated_canary_sha256":a.canary_pin,
               "source_held_sha256":a.source_held_pin,"release_sha256":a.release_pin,
               "fit_receipt_sha256":pin,"scores_sha256":ctx.parent.file_pin(f),"B64_held_forwards":72,
               "glossary_earlier_keys_exact":True,"opened_held_scorer_labels":False,
               "changed_original_checkpoint":False,"wall_s":monotonic()-start,"memory":old.peak("cuda")})


def grade(ctx):
    from grade_e394 import grade_cell,reduce_cells
    from source_e377 import require,write_json
    from source_e394 import HELD,truth

    a=ctx.a
    canary=check_canary(ctx)
    release=check_release(ctx)
    source=check_source(ctx,"held")
    require({p.name for p in a.held_grid.iterdir()}=={f"cell-{i:02d}" for i in range(20)},
            "E394_incomplete_held_grid")
    files=[]
    pins=[]
    for i in range(20):
        path=a.held_grid/f"cell-{i:02d}"
        f=path/"sealed.safe.json"
        ctx.root.own_file(f)
        pin=ctx.parent.file_pin(f)
        row=ctx.parent.read(f,pin)
        require(row["status"]=="E394_held_blind_scores_sealed" and all(row[k]==v for k,v in {**ctx.meta,**identity(ctx,i)}.items())
                and row["runtime"]==canary["runtime"] and row["generated_canary_sha256"]==a.canary_pin
                and row["source_held_sha256"]==a.source_held_pin and row["release_sha256"]==a.release_pin
                and row["fit_receipt_sha256"]==release["fit_receipt_sha256"][i]
                and row["B64_held_forwards"]==72 and row["glossary_earlier_keys_exact"] is True
                and row["opened_held_scorer_labels"] is False and row["changed_original_checkpoint"] is False
                and ctx.root.memory_ok(row["memory"]),"E394_one_of_20_held_scopes_not_exact")
        native=path/"blind.npz"
        ctx.root.own_file(native)
        ctx.parent.verify_file(native,row["scores_sha256"])
        files.append((native,row["scores_sha256"]))
        pins.append(pin)
    labels={r:truth(a.source_held,source,r) for r in HELD}
    stats=[]
    for f,pin in files:
        raw=load_npz(ctx,f,pin,16*1024**2)
        out={r:{k.split("/",1)[1]:v for k,v in raw.items() if k.startswith(r+"/")} for r in HELD}
        stats.append(grade_cell(out,labels))
    result=reduce_cells(stats)
    result.update({**ctx.meta,"status":"E394_complete_generated_registered_evaluation","E394_held_source_sha256":a.source_held_pin,
                   "E394_fit_held_release_sha256":a.release_pin,"generated_canary_sha256":a.canary_pin,
                   "canonical_blind_worker_seals_sha256":pins,"all_20_score_seals_checked_before_labels":True,
                   "older_held_E301_E322_or_old_final_E377_access":False,
                   "no_rows_or_model_artifacts_in_output":True})
    write_json(a.output,result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("source-dev","canary","fit","release","source-held","infer","grade"))
    p.add_argument("--pin",required=True)
    for k in ("e377-stage","e377-source","e377-canary","e364-stage","e364-result","e357-stage","e357-result",
              "e332-stage","e332-result","e332-authorization","fits","output"):
        p.add_argument(f"--{k}",required=True,type=Path)
    for k in ("source-dev","source-held","canary","release"):
        p.add_argument(f"--{k}",type=Path)
        p.add_argument(f"--{k}-pin")
    for k in ("fits-grid","held-grid"):
        p.add_argument(f"--{k}",type=Path)
    p.add_argument("--cell",type=int)
    a=p.parse_args()
    ctx=boot(a)
    modes={"source-dev":lambda c:project_source(c,"dev"),"canary":generated_canary,"fit":run_fit,
           "release":issue_release,"source-held":lambda c:project_source(c,"held"),"infer":infer,"grade":grade}
    modes[a.mode](ctx)


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Transfer and verify exact observed E022 Gaussian x/y across CPU architectures."""

import argparse
from hashlib import sha256
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import kam_prequential_gaussian_backoff as base
import profile_kam_gaussian_archive_fusion as fusion

PROTOCOL = "kam-ld12-gaussian-fusion-exact-input-cross-cpu-v1"
STEM = "ld-gaussian-archive-"
STAGE = Path(__file__).resolve().parents[1]
ARMS, BATCHES = fusion.ARMS, fusion.BATCHES
ARRAYS = ("mean", "logp", "alarms", "reused")


def raw_digest(array):
    return sha256(array.tobytes(order="C")).hexdigest()


def output(arm):
    return dict(zip(ARRAYS,(*arm[0],arm[1],arm[2]),strict=True))


def canonical(a):
    return np.ascontiguousarray(a,dtype="<f8")


def source_identity(stage):
    digest = base.file_hash
    files = sorted(path for parent in ("scripts","source","slurm") for path in (stage/parent).glob("*")
                   if path.is_file() and path.suffix in (".py",".sbatch",".json",".txt"))
    return {p.relative_to(stage).as_posix():digest(p) for p in files}


def freeze(stage, reference):
    assert platform.machine() in ("arm64","aarch64")
    pinned = source_identity(stage)
    source = stage/"source"
    e022 = base.read(source/f"{STEM}backoff-manifest.json")
    selection = base.read(source/f"{STEM}backoff-selection.json")
    result = base.read(source/f"{STEM}backoff-summary.json")
    plan = base.read(source/f"{STEM}fusion-manifest.json")
    prior = base.read(source/f"{STEM}fusion-summary.json")
    assert e022["source_sha256"]==pinned["scripts/kam_prequential_gaussian_backoff.py"]
    assert plan["source_sha256"]==pinned["scripts/profile_kam_gaussian_archive_fusion.py"]
    assert prior["manifest_sha256"]==pinned[f"source/{STEM}fusion-manifest.json"]
    assert plan["frozen_E022_sha256"]=={f"{STEM}backoff-{s}.json":pinned[f"source/{STEM}backoff-{s}.json"]
                                      for s in ("manifest","selection","summary")}
    assert result["selection_sha256"]==pinned[f"source/{STEM}backoff-selection.json"]
    assert result["manifest_sha256"]==selection["manifest_sha256"]==pinned[f"source/{STEM}backoff-manifest.json"]
    assert plan["hazard"]==selection["selected_hazard"]==result["hazard"]==fusion.SHARE==.04
    reference.mkdir(parents=True,exist_ok=True)
    inputs = stage/"inputs"
    inputs.mkdir(exist_ok=True)
    visible, ref_info = {}, {}
    for cohort in base.TEST:
        # Full source truth/events remain local and serve solely to verify the frozen E022 hash.
        material = base.get(cohort,e022)
        assert base.pins(material)==plan["cohort_hashes"][cohort]
        x,y = (canonical(a) for a in material[:2])
        visible[cohort] = {"E022_complete_panel_sha256":plan["cohort_hashes"][cohort], "arrays":{}}
        for name, array in (("x",x),("y",y)):
            path = inputs/f"{cohort}-{name}.npy"
            np.save(path,array,allow_pickle=False)
            visible[cohort]["arrays"][name] = {"file_sha256":base.file_hash(path), "sha256":raw_digest(array),
                                               "bytes":int(array.nbytes), "shape":list(array.shape), "dtype":array.dtype.str}
        ref_info[cohort] = {}
        for n in BATCHES:
            values = output(fusion.staged(x[:n],y[:n]))
            path = reference/f"{cohort}-{n}.npz"
            np.savez_compressed(path,**values)
            parent_cell = prior["results"][cohort][str(n)]
            assert int(values["alarms"].sum())==parent_cell["decisions"]["alarms"]
            assert int(values["reused"].sum())==parent_cell["decisions"]["reactivations"]
            ref_info[cohort][str(n)] = {"file_sha256":base.file_hash(path),
                "flags_sha256":{k:raw_digest(values[k]) for k in ("alarms","reused")},
                "decisions":parent_cell["decisions"],"timing_order":parent_cell["timing_order"]}
    base.write(stage/"manifest.json", {"protocol":PROTOCOL,"sources":pinned,"input_panels":visible,
        "arm64_references":ref_info,"batches":BATCHES,"arms":ARMS,"hazard":fusion.SHARE,
        "forecast_absolute_tolerance":fusion.TOLERANCE,"local_tie_fixture":fusion.tie_fixture(),
        "input_scope":"timed paths load only canonical little-endian FP64 x/y from sealed files, without calling the cohort generator",
        "timing_scope":"one synchronous CPU thread, warm all arms, repeat archived permutation schedule, include output allocation but exclude validation and file writes",
        "output_scope":"archive x86 staged means and realized log densities only after verifying all three x86 implementations, plus decisions for cross-CPU comparison"})


def verify_stage(stage):
    path = stage/"manifest.json"
    lock = base.read(path)
    assert lock["protocol"]==PROTOCOL and lock["sources"]==source_identity(stage)
    assert tuple(lock["batches"])==BATCHES and tuple(lock["arms"])==ARMS
    assert lock["hazard"]==fusion.SHARE and lock["forecast_absolute_tolerance"]==fusion.TOLERANCE
    assert lock["local_tie_fixture"]==fusion.tie_fixture()
    pools = [{k:v for k,v in p.items() if k!="filepath"} for p in threadpool_info()]
    assert pools and all(p["num_threads"]==1 for p in pools), pools
    return lock,base.file_hash(path),pools


def read_visible(stage, cohort, entry):
    def get(name):
        meta = entry["arrays"][name]
        path = stage/"inputs"/f"{cohort}-{name}.npy"
        assert base.file_hash(path)==meta["file_sha256"]
        a = np.load(path,mmap_mode="r",allow_pickle=False)
        assert list(a.shape)==meta["shape"] and a.dtype.str==meta["dtype"] and a.nbytes==meta["bytes"]
        assert raw_digest(a)==meta["sha256"]
        return a
    return get("x"),get("y")


def cases(x,y,expected,benchmark):
    verified = {arm:fusion.replay(x,y,arm,track_candidates=True) for arm in ARMS}
    staged = verified["staged"]
    values = output(staged)
    assert {k: raw_digest(values[k]) for k in ("alarms","reused")}==expected["flags_sha256"]
    errors = {arm:fusion.verify(staged,verified[arm]) for arm in ARMS[1:]}
    for arm in ARMS:
        assert fusion.prefix_invariance(x,y,verified[arm],arm)
    solves = {arm:verified[arm][3] for arm in ARMS[1:]}
    assert solves["fused_occupied"]["archive_candidate_rows_solved"]==solves["fused_dense"]["occupied_candidate_rows"]
    del verified, staged
    timings = {arm:[] for arm in ARMS}
    if benchmark:
        for order in expected["timing_order"]:
            assert sorted(order)==sorted(ARMS)
            for arm in order:
                start = perf_counter()
                result = fusion.replay(x,y,arm)
                timings[arm].append(perf_counter()-start)
                del result
    return values,{"near_to_staged_max_abs_error":errors,"exact_decisions_cross_cpu":True,
        "prefix_invariance":True,"candidate_solves":solves,"timing_wall_seconds":timings,
        "median_wall_seconds":{a:median(v) for a,v in timings.items()} if benchmark else None}


def processor():
    cpuinfo=Path("/proc/cpuinfo")
    if cpuinfo.exists():
        return next((k.split(":",1)[1].strip() for k in cpuinfo.read_text().splitlines()
                     if k.startswith("model name")),platform.processor())
    return platform.processor()


def run(stage,dest,benchmark):
    if benchmark:
        assert platform.machine()=="x86_64"
    lock,digest,pools=verify_stage(stage)
    dest.mkdir(parents=True,exist_ok=True)
    rows,pins={},{}
    for cohort, meta in lock["input_panels"].items():
        x,y = read_visible(stage,cohort,meta)
        rows[cohort]={}
        for n in BATCHES if benchmark else (1,):
            values, row = cases(x[:n],y[:n],lock["arm64_references"][cohort][str(n)],benchmark)
            path=dest/f"{cohort}-{n}.npz"
            np.savez_compressed(path,**values)
            pins[path.name]=base.file_hash(path)
            rows[cohort][str(n)]=row
    base.write(dest/("summary.json" if benchmark else "smoke.json"),{"protocol":PROTOCOL,"manifest_sha256":digest,
        "output_sha256":pins,"timed_benchmark":benchmark,"platform":platform.platform(),"machine":platform.machine(),
        "cpu_model":processor(),"numpy":np.__version__,"threadpools":pools,"tie_fixture":fusion.tie_fixture(),"results":rows})


def compare(stage, local, remote, out):
    lock, proof, _=verify_stage(stage)
    receipt=base.read(remote/"summary.json")
    assert receipt["protocol"]==PROTOCOL and receipt["manifest_sha256"]==proof
    assert receipt["timed_benchmark"] and receipt["machine"]=="x86_64"
    assert all(p["num_threads"]==1 for p in receipt["threadpools"])
    table, outcome={}, True
    for cohort, cases_of_cohort in lock["arm64_references"].items():
        table[cohort]={}
        for n,cell in cases_of_cohort.items():
            filename=f"{cohort}-{n}.npz"
            left,right=(directory/filename for directory in (local,remote))
            assert base.file_hash(left)==cell["file_sha256"] and base.file_hash(right)==receipt["output_sha256"][filename]
            with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
                assert set(a.files)==set(b.files)==set(ARRAYS)
                assert all(np.array_equal(a[k],b[k]) for k in ("alarms","reused"))
                errors={k:float(np.abs(a[k]-b[k]).max()) for k in ("mean","logp")}
                assert all(np.isfinite(v) for v in errors.values())
            x86_cell = receipt["results"][cohort][n]
            assert x86_cell["exact_decisions_cross_cpu"] and x86_cell["prefix_invariance"]
            bounds = {arm: {"mean": errors["mean"]+err["conditional_mean"],
                            "logp":errors["logp"]+err["realized_log_density"]}
                      for arm,err in x86_cell["near_to_staged_max_abs_error"].items()}
            worst = max(*errors.values(),*(v for row in bounds.values() for v in row.values()))
            passed=worst<=lock["forecast_absolute_tolerance"]
            outcome &= passed
            table[cohort][n]={"cross_cpu_staged_max_abs_error":errors,
                              "x86_fused_to_arm64_staged_triangle_upper_bounds":bounds,
                              "exact_alarms_and_reactivations":True,"error_gate_passed":passed}
    base.write(out,{"protocol":PROTOCOL,"manifest_sha256":proof,"x86_receipt_sha256":base.file_hash(remote/"summary.json"),
                    "cross_cpu_error_gate_passed":outcome,"results":table})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","smoke","run","compare"))
    parser.add_argument("stage",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--local-reference",type=Path)
    parser.add_argument("--remote-replay",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action=="freeze":
            freeze(args.stage,args.output)
        elif args.action=="compare":
            compare(args.stage,args.local_reference,args.remote_replay,args.output)
        else:
            run(args.stage,args.output,args.action=="run")

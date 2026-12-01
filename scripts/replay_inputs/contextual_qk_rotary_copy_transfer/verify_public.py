"""Check the fixed-pair rotary readout and recreate generated array digests."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"
GEOMETRY = ROOT.parent / "contextual_qk_geometry"
FIXED_FILES = ("DESIGN.md", "README.md", "rotary_copy.py", "run_wave.py", "protocol.json", "execution-lock.json",
               "verify_public.py", *(f"receipts/{name}" for name in ("manifest.json",
                   "independent-verification.json", "aggregate.json", "fit-admission.json",
                   "wave-start.json", "wave-finish.json")))
FILES = (*FIXED_FILES, *(p.relative_to(ROOT).as_posix() for p in sorted((RECEIPTS/"fit-seals").glob("*.json"))))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regenerate(cfg, sealed):
    import numpy as np
    import rotary_copy as runner
    known, novel = runner.combinations()
    tr = cfg["training"]
    arrays = {}
    for seed in cfg["seeds"]:
        arrays[f"train-{seed}.npz"] = (runner.generate(
            known, tr["steps"]*tr["batch"], tr["width"],seed,tr["split"]), known)
    for name,grid in (("dev",known),("known",known),("novel",novel)):
        c = cfg["data"][name]
        data = runner.generate(grid,len(grid)*c["examples_per_delay"],c["width"],c["seed"],c["split"])
        arrays[f"{name}.npz"] = data,grid
        if name!="dev":
            arrays[f"{name}-short.npz"] = runner.cropped(data),grid
    rows = {}
    require(set(arrays)==set(sealed),"Regenerated array roster differs")
    for name,(data,grid) in arrays.items():
        counts = runner.validate_episode(data,grid)
        b = BytesIO()
        np.savez(b,x=data[0],y=data[1],d=data[2])
        require(sha256(b.getvalue()).hexdigest()==sealed[name]["archive_sha256"] and
                {str(k):v for k,v in counts.items()}==sealed[name]["counts"],"Regenerated archive differs")
        width = data[0].shape[1]
        prior = rows.setdefault(width,set())
        new = {row.tobytes() for row in data[0]}
        require(len(new)==len(data[0]) and prior.isdisjoint(new),"Regenerated inputs overlap")
        prior.update(new)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data",action="store_true",help="Recreate and verify all generated arrays without models")
    args = p.parse_args()
    require(read(ROOT/"publication-manifest.json")=={
        "version":1,"sha256":{name:digest(ROOT/name) for name in FILES}},"Package hashes differ")
    cfg, ex = (read(ROOT/n) for n in ("protocol.json","execution-lock.json"))
    lock, result, verification, admission, wave = (read(RECEIPTS/n) for n in ("manifest.json","aggregate.json",
        "independent-verification.json","fit-admission.json","wave-finish.json"))
    require(ex=={"code_sha256":digest(ROOT/"rotary_copy.py"),"protocol_sha256":digest(ROOT/"protocol.json")}
            and lock["execution_sha256"]==digest(ROOT/"execution-lock.json")
            and lock["protocol_sha256"]==ex["protocol_sha256"]
            and cfg["design_sha256"]==digest(ROOT/"DESIGN.md"),"Code or protocol seal differs")
    parent_pins=read(GEOMETRY/"execution-lock.json")["upstream_sha256"]
    for path,expected in cfg["parent_pins_sha256"].items():
        actual=parent_pins[path] if path.startswith("pinned/") else digest(GEOMETRY/path)
        require(actual==expected,"Pinned upstream source differs")
    require(verification["manifest_sha256"]==verification["independent_manifest_sha256"]==digest(RECEIPTS/"manifest.json")
            and verification["result_sha256"]==digest(RECEIPTS/"aggregate.json")
            and verification["fit_admission_sha256"]==digest(RECEIPTS/"fit-admission.json")
            and verification["exact_array_replay"] is True and lock["split_overlap_zero"] is True,"Independent seal differs")
    gate=lock["fidelity"]
    require(gate["additive_T4_fixture"]["max_logit_error"]==gate["additive_T4_fixture"]["max_grad_error"]==0
            and sum(gate["mask_calls"].values())==72 and all(v==0 for v in gate["causal_max_logits"].values()),
            "Matched fidelity differs")
    require(max(v["fp64_max_error"] for v in gate["relative_formula"].values())<=cfg["fidelity"]["formula_fp64_max_error"]
            and max(v["fp32_max_error"] for v in gate["relative_formula"].values())<=cfg["fidelity"]["formula_fp32_max_error"],
            "Analytic relative score check differs")
    require(len(wave["fits"])==6 and all(k["exit"]==0 for k in wave["fits"])
            and read(RECEIPTS/"wave-start.json")["workers"]==3,"Wave resource or completion differs")
    expected={f"{arm}-{seed}" for arm in cfg["arms"] for seed in cfg["seeds"]}
    require(set(admission)==expected and verification["checkpoint_count_verified"]==30,"Fit matrix differs")
    for seed in cfg["seeds"]:
        fingerprints=set()
        for arm in cfg["arms"]:
            key=f"{arm}-{seed}"
            path=RECEIPTS/"fit-seals"/f"{key}.json"
            receipt=read(path)
            require(digest(path)==admission[key] and receipt["test_opened"] is False
                    and receipt["manifest_sha256"]==verification["manifest_sha256"]
                    and receipt["train_sha256"]==lock["arrays"][f"train-{seed}.npz"]["archive_sha256"]
                    and set(receipt["trace"])==set(map(str,cfg["training"]["checkpoints"])),
                    "Fit receipt or train archive differs")
            fingerprints.add(receipt["initial_sha256"])
        require(len(fingerprints)==1,"Paired initialization differs")
    require(lock["held_delays"]==[4,5,14,15,24,25,34,35] and
            set(lock["held_delays"]).isdisjoint(lock["fitted_delays"]),"Delay grid differs")
    primary=result["primary"]
    points=[]
    for seed in cfg["seeds"]:
        rows=result["seed_level_accuracy_nll"][str(seed)]
        a,r=(mean(rows[arm][f"novel:80:{offset}"]["accuracy"] for offset in (193,-241)) for arm in cfg["arms"])
        points.append(r-a)
    require(points==primary["per_seed"] and isclose(mean(points),primary["delta"])
            and primary["positive_seeds"]==sum(d>0 for d in points)==0,"Primary paired estimates differ")
    control=result["known_short_control"]
    health=min(control["rotary"],control["additive"])>=.30
    transfer=(health and primary["delta"]>=.05 and primary["paired_95pct"][0]>0
              and primary["positive_seeds"]>=2 and primary["rotary"]>=.25 and control["paired_95pct"][0]>-.03)
    precision=result["rotary_shift_numerics"].values()
    numeric=all(r["max_raw_fp32_error"]<=1e-4 and r["different_predictions"]==0 for r in precision)
    require(result["registered_capability_floor"] is health is True
            and result["registered_transfer_gate"] is transfer is False
            and result["registered_combined_pass"] is False and result["registered_numerical_gate"] is numeric is True,
            "Registered outcomes differ")
    require(sum(r["compared_logit_elements"] for r in precision)==913920,"Shift fidelity comparison count differs")
    for offset in cfg["data"]["test_offsets"]:
        row=result["all_paired_controls"][f"known:80:{offset}"]
        require(row["delta"]>.25 and row["positive_seeds"]==3 and row["paired_95pct"][0]>0,
                "Descriptive known-delay transfer differs")
    if args.data:
        regenerate(cfg,lock["arrays"])
    print("Verified six fit receipts, 30 checkpoint pins, eight generated input arrays, and registered transfer/numeric outcomes.")


if __name__=="__main__":
    main()

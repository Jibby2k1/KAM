"""Verify the E132 aggregate package, without reopening model or input rows."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_bytes())


def hash_file(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    manifest = load(BASE / "publication-manifest.json")
    expect = manifest["sha256"]
    actual = {str(f.relative_to(BASE)) for f in BASE.rglob("*") if f.is_file()}
    assert actual == set(expect) | {"publication-manifest.json"}
    assert all(hash_file(BASE / f) == value for f,value in expect.items())
    evidence = BASE / "receipts"
    verification = load(evidence / "independent-verification.json")
    assert verification["array_files_exact"] == verification["array_files_recreated"] == 8
    assert verification["manifest_recreated_bitwise"]
    prior = load(evidence / "manifest.json")
    assert verification["archive_pins"] == {f:x["sha256"] for f,x in prior["arrays"].items()}
    assert verification["rival_selection_sha256"] == hash_file(evidence/"calibration"/"selection.json")
    assert verification["confirmation_sha256"] == hash_file(evidence/"confirmation"/"result.json")
    final = load(evidence / "confirmation" / "result.json")
    fits = {p.stem:p for p in (evidence / "fits").glob("*.json")}
    assert len(fits) == len(final["fit_admission"]) == 20
    assert {key:hash_file(path) for key,path in fits.items()} == final["fit_admission"]
    config = load(BASE/"design.json")
    ages = set(map(str,config["training"]["checkpoints"]))
    for key,path in fits.items():
        fit = load(path)
        seed, arm = fit["seed"],fit["arm"]
        train = f"train-{seed}"
        assert key == f"{arm}-{seed}" and fit["layout"] == config["arms"][arm]
        assert fit["opened"] == [train,"dev"] and set(fit["trace"]) == ages
        assert fit["train_sha256"] == prior["arrays"][train]["sha256"]
        assert fit["manifest_sha256"] == hash_file(evidence/"manifest.json")
        assert fit["initial_sha256"] == prior["preflight"]["initialization"][str(seed)][arm]
    for r in prior["preflight"]["initialization"].values():
        assert len(r) == 4 and len(set(r.values())) == 1
    wave = load(evidence/"wave-finish.json")
    active = max_active = 0
    jobs = wave["jobs"]
    assert len(jobs)==20 and all(j["exit"]==0 for j in jobs)
    assert {f'{j["arm"]}-{j["seed"]}' for j in jobs} == set(fits)
    events=sorted((j[field],inc) for j in jobs for field,inc in (("start",1),("end",-1)))
    for _,inc in events:
        active += inc
        assert active >= 0
        max_active = max(max_active,active)
    assert max_active == 2 and active == 0
    distance=final["result"]["distance_descriptive"]
    for v in distance.values():
        for kind,r in v.items():
            assert r["high"]["1_to_7"]["seed_code_cells"] == {"pool":120,"selected":40}[kind]
            assert r["high"]["8_to_15"]["seed_code_cells"] == r["high"]["16_to_31"]["seed_code_cells"] == 0
            assert r["low"]["1_to_7"]["seed_code_cells"] == 0
            assert sum(n["seed_code_cells"] for n in r["low"].values()) == {"pool":120,"selected":40}[kind]
    subprocess.run([sys.executable,"-B",str(BASE/"verify_factorial.py"),str(evidence)],check=True)
    print("Verified 20 fit receipts, 100 archived checkpoint pins, the two-worker cap and distance support.")
    print("Verified E132 aggregate publication payload.")


if __name__ == "__main__":
    main()

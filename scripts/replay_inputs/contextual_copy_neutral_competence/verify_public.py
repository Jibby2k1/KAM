"""Verify the published neutral-competence aggregate and resume receipts."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    public=load(BASE/"publication-manifest.json")
    actual={str(x.relative_to(BASE)) for x in BASE.rglob("*") if x.is_file()}
    assert actual==set(public["sha256"]) | {"publication-manifest.json"}
    assert all(digest(BASE/x)==v for x,v in public["sha256"].items())
    receipt=BASE/"receipts"
    phases=load(receipt/"assessment"/"receipt.json")
    data=load(receipt/"manifest.json")
    verification=load(receipt/"independent-verification.json")
    assert len(verification["independent_archive_hashes"])==4
    assert verification["independent_archive_hashes"]=={n:v["sha256"] for n,v in data["archives"].items()}
    assert verification["identical_frozen_manifest_sha256"]==digest(receipt/"manifest.json")
    assert verification["calibrated_choices_verified"]==384
    assert verification["held_query_forward_calls"]==0
    fits={p.stem:p for p in (receipt/"fits").glob("*.json")}
    assert len(fits)==8 and {k:digest(v) for k,v in fits.items()}==phases["fit_receipts"]
    seeded={str(v) for v in load(BASE/"protocol.json")["seeds"]}
    added=0
    for name,p in fits.items():
        f=load(p)
        assert name==f["model"] and str(f["seed"]) in seeded
        assert f["added_updates"]==1024 and f["age"]==2048
        train=f'train-{f["seed"]}'
        assert f["opened"]==[train]
        assert f["train_sha256"]==data["archives"][train]["sha256"]
        assert f["manifest_sha256"]==digest(receipt/"manifest.json")
        assert f["resumed_sha256"]==data["resume_file_pins"][name]
        parity=f["one_batch_resume_parity"]
        assert parity["model_bitwise"] and parity["optimizer_state_bitwise"]
        added+=f["train_token_visits"]
    assert added==12582912
    wave=load(receipt/"wave-finish.json")
    assert {j["key"] for j in wave["jobs"]}==set(fits) and len(wave["jobs"])==8
    assert all(not j["exit"] for j in wave["jobs"])
    active=largest=0
    for _,inc in sorted((j[field],n) for j in wave["jobs"] for field,n in (("start",1),("end",-1))):
        active+=inc
        largest=max(largest,active)
    assert largest==wave["max_workers"]==2 and active==0
    subprocess.run([sys.executable,"-B",str(BASE/"verify_pilot.py"),str(receipt)],check=True)
    print("Verified eight bitwise resume receipts, 8,192 added updates and the two-worker cap.")
    print("Verified count-only publication package.")


if __name__=="__main__":
    main()

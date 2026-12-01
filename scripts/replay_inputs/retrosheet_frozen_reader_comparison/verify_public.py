"""Cross-check both aggregate-only Retrosheet model receipts and scope rules."""
from hashlib import sha256
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


ROW="strict_all_eight_order_specific"
LEGAL_MODELS={"untouched",*(f"{a}-{s}" for a in ("kam","dot") for s in (731201,731211,731221))}
for line in (BASE/"SHA256SUMS").read_text().splitlines():
    expected,name=line.split()
    assert digest(BASE/name)==expected
locks={}
for device in ("apple","cuda"):
    r=BASE/"receipts"/device
    lock=load(r/"trial-lock.json")
    locks[device]=lock
    result=load(r/"aggregate.json")
    score=load(r/"score-seal.json")
    cal=load(r/"guard-calibration.json")
    assert not score["gold_read"] and not cal["opened_test_guards_before_threshold_freeze"]
    assert result["counts_only"] and result["raw_sha256"]==score["raw_sha256"]
    for record in (score,result):
        assert record["trial_lock_sha256"]==digest(r/"trial-lock.json")
    for record in (cal,result):
        assert record["score_seal_sha256"]==digest(r/"score-seal.json")
    assert result["guard_calibration_sha256"]==digest(r/"guard-calibration.json")
    for name in ("protocol","score","grade"):
        f=BASE/device/(name+(".json" if name=="protocol" else ".py"))
        assert lock[name+"_sha256"] == digest(f)
    models=result["model_results"]
    assert set(models)==({"untouched"} if device=="apple" else LEGAL_MODELS)
    for tag,value in models.items():
        t=value["primary"]["test"]
        assert t["reversal"][ROW]["count"]==0 and t["reversal"][ROW]["denominator"]==12
        assert t["stable"][ROW]["denominator"]==8 and not value["calibration"]["passes"]
        assert value["guard"]["test"]["calibrated"] is None
        guards=value["guard"]["test"]["native"]["all"]
        for cell in ("absent_date","ambiguous_slot"):
            assert guards[cell]["rejected"]["count"]==(40 if device=="apple" else 0)
            assert guards[cell]["rejected"]["denominator"]==40
        if device=="apple":
            assert guards["unique_present"]["accepted"]["count"]==0
        if tag!="untouched":
            assert lock["adapter_pins"][tag]==value["model"]["checkpoint_sha256"]
    if device=="cuda":
        assert not result["test_only_architecture_gate"]["gate_passed"]
        assert set(load(r/"all-reader-generated-canaries.json"))==LEGAL_MODELS
        sched=(r/"scheduler.txt").read_text()
        assert "53707823|COMPLETED|joel.harley|00:02:56|0:0|hpg-rtx6000|" in sched
        assert "53705888|FAILED|" in sched and "53706600|FAILED|" in sched
for name in ("blind","truth","reader_admission_sha256","loaders","adapter_pins"):
    assert locks["apple"][name]==locks["cuda"][name]
print("Verified identical source panels, exact adapter pins, safely graded aggregate scopes, and both CUDA retries.")

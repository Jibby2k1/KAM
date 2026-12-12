"""Independent audit of xpieceaux-v1. Reads only the receipts directory."""
from pathlib import Path
import sys, re, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent / "receipts"
ARCH = ("dot", "radial")
PANEL = ("XSum", "arXiv")
STEPS = (1024, 2048)
BASE = range(46101, 46110)
BLOCK = 32 * 150

def read_one(arch, seed, arm):
    path = ROOT / f"{arch}-{seed}-{arm}.npz"
    fields = Path(str(path)+".sha256").read_text().split()
    assert fields == [hashlib.sha256(path.read_bytes()).hexdigest(), path.name], path
    with np.load(path, allow_pickle=False) as receipt:
        assert len(receipt.files) == 8
        assert set(receipt.files) == {"init","head","trace","rows"} | {
            f"p{step}_{p}" for step in STEPS for p in range(2)}
        x = dict(receipt)
    assert x["init"].shape == x["head"].shape == ()
    assert x["trace"].shape == (7,) and len(set(x["trace"])) == 7, path
    for h in [x["init"].item(), x["head"].item(), *x["trace"]]:
        assert re.fullmatch("[a-f0-9]{64}", h), path
    assert (x["init"].item() == x["trace"][0]) == (arm not in "FS"), path
    r = x["rows"]
    assert r.shape == (2048,7) and r.dtype == np.float32 and np.isfinite(r).all(), path
    assert (r[:,[0,1,4,5]] > 0).all() and (abs(r[:,3]) <= 1.000001).all(), path
    assert ((r[:,2] >= 0) & (r[:,2] <= 1)).all(), path
    np.testing.assert_allclose(r[:,2]*BLOCK,np.rint(r[:,2]*BLOCK),atol=.0005,rtol=0)
    np.testing.assert_allclose(r[:,6],.1,rtol=1e-5,atol=0)
    for step in STEPS:
        for p in range(2):
            v = x[f"p{step}_{p}"]
            assert v.shape == (64,4) and v.dtype == np.float64 and np.isfinite(v).all(), path
            assert (v[:,[0,2]]>0).all(), path
            hits = v[:,[1,3]]
            assert ((hits >= 0) & (hits <= BLOCK) & (hits == np.rint(hits))).all(), path
    return x

def audit(mode):
    n = 3 if mode == "pilot" else 9
    data = {}
    traces = set()
    identities = set()
    for i,seed in enumerate(BASE):
        arms = "BFS" + ("TRE" if mode != "base" and i<n else "")
        for arch in ARCH:
            ref = None
            for arm in arms:
                x = data[arch,seed,arm] = read_one(arch,seed,arm)
                identifiers = (x["init"].item(), x["head"].item())
                if ref is None:
                    if arch == ARCH[0]:
                        assert all(h not in identities for h in identifiers)
                        identities.update(identifiers)
                    ref = data[ARCH[0],seed,"B"]
                assert identifiers == (ref["init"].item(),ref["head"].item()), (arch,seed,arm)
                if arm in "FS":
                    assert x["trace"][0] == data[ARCH[0],seed,"F"]["trace"][0]
                for h in x["trace"][1:]:
                    assert h not in traces, (arch,seed,arm,h)
                    traces.add(h)
                # Identical language pass before the first update. R/E have different labels.
                v = x["rows"][0]
                b = data[arch,seed,"B"]["rows"][0]
                cols = [0,4] if arm in "RE" else list(range(7))
                np.testing.assert_array_equal(v[cols],b[cols])
    print(f"PASS {len(data)} sealed files, {len(traces)} distinct post-update hashes; "
          "paired initial decoder/probe, zero-marker controls, shapes, counts and norm ratios.")
    print("Hashes establish receipt consistency, not a recomputation of missing model weights.")
    return data

def report(mode):
    data = audit(mode)
    n = 3 if mode=="pilot" else 9
    stages = [("F","BS",9)]
    if mode!="base":
        stages.append(("T","BRE",n))
    rng = np.random.default_rng(47003)
    seeds = rng.multinomial(9,np.full(9,1/9),size=60000)/9
    blocks = [rng.multinomial(64,np.full(64,1/64),size=60000)/64 for _ in PANEL]
    gate = True
    for target,controls,m in stages:
        if target=="T":
            assert gate == (m==9), "Incorrect stage for the base gate"
        ok = [True,True]
        print("Training: decoder arm steps LM_NLL probe_BCE probe_hit_rate cosine LM_grad probe_grad scale")
        for arch in ARCH:
            for arm in controls+target:
                curve = np.stack([data[arch,s,arm]["rows"] for s in BASE[:m]]).mean(0,dtype=np.float64)
                begin = 0
                for end in [32,128,512,1024,1536,2048]:
                    print(arch,arm,f"{begin+1}-{end}", *[f"{z:.9f}" for z in curve[begin:end].mean(0)])
                    begin=end
        print("Eval: step decoder panel arm n NLL exp_NLL top1_fraction probe_BCE probe_hit_fraction")
        for step in STEPS:
            for arch in ARCH:
                for p,name in enumerate(PANEL):
                    byarm={}
                    for arm in controls+target:
                        raw = np.stack([data[arch,s,arm][f"p{step}_{p}"] for s in BASE[:m]])
                        byarm[arm] = raw[:,:,0]/BLOCK
                        loss,acc,bce,hit = raw.sum(axis=(0,1))/(m*64*BLOCK)
                        print(step,arch,name,arm,m,*[f"{z:.10f}" for z in (loss,np.exp(loss),acc,bce,hit)])
                    for c in controls:
                        x = byarm[c]-byarm[target]
                        point = x.mean()
                        wins = int(np.count_nonzero(x.mean(axis=1)>0))
                        print("control-minus-treatment",step,arch,name,c+"-"+target,
                              f"{point:+.10f}",f"{wins}/{m}",end=" ")
                        if step==2048 and target=="F" and p==1:
                            gate &= bool(point>0 and wins>=6)
                        if m<9 or step!=2048:
                            print("descriptive")
                            continue
                        samples = np.einsum("ij,ij->i",seeds @ x,blocks[p])
                        np.testing.assert_allclose(samples[:3],
                            [np.average(np.average(x,axis=0,weights=w),weights=u)
                             for w,u in zip(seeds[:3],blocks[p][:3])],rtol=0,atol=1e-14)
                        lo,hi = np.quantile(samples,[.025/20,1-.025/20],method="linear")
                        passed = bool(lo>0 and wins>=8)
                        ok[p] &= passed
                        print(f"[{lo:+.10f}, {hi:+.10f}]", "PASS" if passed else "FAIL")
        if target=="F":
            print("Stage choice", "aux" if gate else "pilot")
        if m==9:
            print(target,"arXiv",ok[1],"cross-source",all(ok))
        else:
            print("Pilot descriptive only")

if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["base"],["aux"],["pilot"]):
        sys.exit("Use python check_independent.py base|aux|pilot without -O")
    report(sys.argv[1])

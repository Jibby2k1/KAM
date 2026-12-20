"""Run with Python 3 from this directory. Checks summaries, not raw examples or refits."""
import csv
import math
from pathlib import Path
import subprocess
import tempfile
import sys
import itertools

if not __debug__:
    raise RuntimeError("Enable assertions")

def read(name):
    with open(name + ".csv", newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))

def eq(a, b):
    assert abs(float(a)-float(b)) < 1e-9, (a, b)

def contrast(m, k):
    if k.startswith("share_"):
        i = "EPNVF".index(k[-1])
        values = []
        for code in (x for x in m if len(x)==5 and set(x)<=set("01") and x[i]=="0"):
            size=code.count("1")
            weight=math.factorial(size)*math.factorial(4-size)/120
            values.append(weight*(m[code[:i]+"1"+code[i+1:]]-m[code]))
        assert len(values)==16
        return sum(values)
    if k.startswith("drop_"):
        i = "EPNVF".index(k[-1])
        return m["11111"]-m["1"*i+"0"+"1"*(4-i)]
    if k=="interaction":
        return m["TT"]-m["AT"]-m["TA"]+m["AA"]
    a,b=k.split("-")
    return m[a]-m[b]

directions={}
for r in read("errors/directions"):
    eq(float(r["aligned"])-float(r["cost"]),r["net"])
    directions.setdefault((r["family"],r["kind"]),{"zero":0})[r["arm"]]=float(r["direction"])
for r in read("errors/contributions"):
    eq(float(r["direction"])*float(r["scale"]),r["aligned"])
    eq(float(r["aligned"])-float(r["cost"]),r["net"])

for folder,count in [("paths",64),("affine",32),("errors",52)]:
    err=folder=="errors"
    def group(r):
        return r["family"],r["kind" if err else "strength"]
    panels={}
    for r in read(folder + "/means"):
        eq(math.exp(float(r["nll"])),r["ppl"])
        panels.setdefault(group(r),{})[r["arm"]]=float(r["gain"])
        if r.get("alignment"):
            eq(float(r["alignment"])-float(r["cost"]),r["gain"])
    decisions=read(folder+"/decisions")
    starts=read(folder+"/starts")
    assert len(decisions)==count and len(starts)==6*count
    assert len({(*group(d),d["contrast"]) for d in decisions})==count
    for d in decisions:
        m=panels[group(d)]
        name=d["contrast"]
        signed=name.startswith("direction.")
        mu=float(d["mean"])
        eq(mu,contrast(directions[group(d)] if signed else m,name.split(".")[-1]))
        vals=[float(r["value" if err else "gain"]) for r in starts
              if group(r)==group(d) and r["contrast"]==name]
        assert len(vals)==6
        eq(sum(vals)/6,mu)
        pos=sum(v>0 for v in vals)
        neg=sum(v<0 for v in vals)
        assert (pos,neg)==(int(d["positive"]),int(d["negative"]))
        limit=0 if signed else .001
        gain=mu>=limit and float(d["low" if err else "lower"])>0 and pos>=5 and float(d["delete_min"])>0
        harm=mu<=-limit and float(d["high" if err else "upper"])<0 and neg>=5 and float(d["delete_max"])<0
        assert d["decision"]==("gain" if gain else "harm" if harm else "unresolved")
    print(folder, count, "contrasts and decisions verified")

assert len(read("paths/dev"))==936 and len(read("affine/dev"))==144
for r in read("paths/scores"):
    for k in ["qk_first","qk_second","qk_both","paired_v","paired_f","previous_error","full_error"]:
        eq(r[k],0)
for r in read("affine/projection"):
    assert int(r["rank"])==48 and float(r["normal"])<1e-8
for r in read("affine/numerics"):
    assert float(r["qr"])<2.1e-14 and float(r["cell"])<2.6e-7
with tempfile.TemporaryDirectory() as folder:
    dest=Path(folder)
    child=[sys.executable,"-B"]
    subprocess.run(child+["paths.py","paths/decisions.csv","affine/decisions.csv","paths/means.csv","paths/ranks.csv",dest/"paths.svg"],check=True)
    assert (dest/"paths.svg").read_bytes()==Path("paths.svg").read_bytes()
    (dest/"decisions.csv").write_bytes(Path("errors/decisions.csv").read_bytes())
    subprocess.run(child+[Path("errors/plot.py").resolve()],cwd=dest,check=True)
    assert (dest/"errors.svg").read_bytes()==Path("errors/errors.svg").read_bytes()
    assert subprocess.check_output(child+["proof/example.py"])==Path("proof/example.log").read_bytes()
print("Arithmetic checks and both figures reproduced")

"""Recompute aggregate contrasts and decisions. Run with Python 3, assertions on."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile

if not __debug__:
    raise RuntimeError("Run without -O")

def read(name):
    with open(name + ".csv", encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))

def equal(x, y):
    assert abs(float(x) - float(y)) < 1e-9, (x, y)

for row in read("blocked/terms"):
    equal(row["signed"], float(row["between"]) + float(row["within"]))
    equal(row["gain"], float(row["signed"]) - float(row["cost"]))

for branch, keys, name, fields in [
    ("blocked", ("mode", "family"), "comparison", ("gain", "low", "high")),
    ("parts", ("family", "strength"), "contrast", ("mean", "lower", "upper")),
]:
    def panel(r):
        return tuple(r[k] for k in keys)
    values = {}
    for row in read(branch + "/means"):
        equal(math.exp(float(row["nll"])), row["ppl"])
        values.setdefault(panel(row), {})[row["arm"]] = float(row["gain"])
        if row.get("alignment"):
            equal(row["gain"], float(row["alignment"]) - float(row["cost"]))
    starts = read(branch + "/starts")
    results = read(branch + "/decisions")
    assert len(results) == 48 and len(starts) == 288
    for row in results:
        m = values[panel(row)]
        key = row[name]
        x, lo, hi = (float(row[k]) for k in fields)
        if key == "(UF-UL)-(F-L)":
            expected = m["UF"] - m["UL"] - m["F"] + m["L"]
        elif key in ("embedding", "rest", "interaction", "geometry"):
            a, b, c, d = (m[k] for k in ("00", "10", "01", "11"))
            expected = {"embedding": (b-a+d-c)/2, "rest": (c-a+d-b)/2,
                        "interaction": d-b-c+a, "geometry": d-a-m["11w"]+m["00w"]}[key]
        else:
            left, right = key.split("-")
            expected = m[left] - m[right]
        equal(x, expected)
        xs = [float(r["gain"]) for r in starts if panel(r) == panel(row) and r[name] == key]
        assert len(xs) == 6
        equal(sum(xs)/6, x)
        pos, neg = sum(t > 0 for t in xs), sum(t < 0 for t in xs)
        assert pos == int(row["positive"]) and neg == int(row["negative"])
        gain = x >= .001 and lo > 0 and pos >= 5 and float(row["delete_min"]) > 0
        harm = x <= -.001 and hi < 0 and neg >= 5 and float(row["delete_max"]) < 0
        assert row["decision"] == ("gain" if gain else "harm" if harm else "unresolved")
    print(branch, "48 decisions checked")

assert len(read("parts/dev")) == 264
for r in read("parts/ranks"):
    equal(r["variance"], r["restored"])
g = {(r["kind"], r["step"], r["arm"]): float(r["gain"]) for r in read("gradient/means")}
rows = read("gradient/contrasts")
assert len(rows) == 12
for r in rows:
    p = r["kind"], r["step"]
    equal(g[p + ("hit",)] - g[p + (r["ref"],)], r["delta"])
    ok = all(float(r[k]) > 0 for k in ("lower","role1","role2","delete_min","delta_gradient"))
    assert int(r["passes"]) == int(ok and int(r["positive"]) >= 5) == 0
derivatives = read("gradient/derivatives")
assert len(derivatives) == 24 and all(int(row["flag"]) == 0 for row in derivatives)
with tempfile.TemporaryDirectory() as dest:
    for script, x, y, svg in [
        ("plot.py","parts/means.csv","parts/ranks.csv","swap.svg"),
        ("gradient/plot.py","gradient/means.csv","gradient/contrasts.csv","gradient/gradient.svg"),
    ]:
        out = Path(dest) / Path(svg).name
        subprocess.run([sys.executable, "-B", script, x, y, out], check=True)
        assert out.read_bytes() == Path(svg).read_bytes()
print("12 local update decisions, 24 derivative flags and both charts checked")

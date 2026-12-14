"""Verify published point estimates and decisions from aggregate inputs.

Run with python3 check_tables.py. Individual predictions needed to resample
the intervals are intentionally excluded.
"""
from pathlib import Path
import csv
import math

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
root = Path(__file__).resolve().parent

def rows(key, name):
    with (root / f"{key}-{name}.csv").open() as f:
        return list(csv.DictReader(f))

def check(test, calculated):
    assert abs(calculated - float(test["mean"])) < 1e-10, (test, calculated)
    count = int(test["positive"])
    up = float(test["low"]) > 0 and float(test["min_delete"]) > 0 and count >= 13
    down = float(test["high"]) < 0 and float(test["max_delete"]) < 0 and count <= 3
    assert int(test["decision"]) == int(up) - int(down), test

def read(key):
    scores = {}
    for row in rows(key, "scores"):
        arm = row.get("arm") or row["backbone"] + row["step"]
        idx = row["model"], row["training"], arm
        assert idx not in scores
        scores[idx] = row
        nll = float(row["nll"])
        assert abs(math.exp(nll) - float(row["ppl"])) < 1e-9
        assert abs(nll - float(row["binary"]) - float(row["cond"])) < 1e-10
        assert abs(float(row["cond"]) - float(row["new"]) - float(row["familiar"])) < 1e-10
    return scores

counts = dict(onset=32, sham=24, duration=48, average=24, timing=48, balanced=48, phase=24, bias=56)
data = {key: read(key) for key in counts if key != "phase"}
for key, count in counts.items():
    tests = rows(key, "tests")
    assert len(tests) == len({(t["model"], t["contrast"]) for t in tests}) == count
    for t in tests:
        h, *args = t["contrast"].split("_")
        def value(arm, metric, study=key):
            return float(data[study][t["model"], h, arm][metric])
        if key == "phase":
            tag, metric = args
            def cost(study, a):
                if metric == "conditional":
                    return value(a + "0", "cond", study)
                return value(a + "DR", "nll", study)
            def early(study):
                return cost(study, "L") - cost(study, "E")
            if tag == "schedule":
                estimate = early("timing") - early("balanced")
            else:
                study = {"original": "timing", "matched": "balanced"}[tag]
                estimate = sum(cost(study, a) * s for a, s in zip("ELBR", (1, 1, -1, -1)))
        else:
            a, vs, b, *suffix = args
            assert vs == "vs"
            def saving(end, metric):
                return value(b + end, metric) - value(a + end, metric)
            if key in ("duration", "onset"):
                step, = suffix
                if step == "change":
                    estimate = saving("1024", "cond") - saving("512", "cond")
                elif step == "DR":
                    estimate = saving("DR1024", "nll")
                else:
                    estimate = saving(step, "cond")
            else:
                estimate = saving("".join(suffix[:-1]), suffix[-1])
        check(t, estimate)
    print(key, len(tests), "point estimates and decision flags checked")

genre = {}
for r in rows('meantransfer', 'scores'):
    if r['policy'] == 'refitted':
        genre[r['source'],r['model'],r['objective'],r['arm']] = r
tests = rows('meantransfer', 'tests')
assert len(tests) == 84 and len(genre) == 48
for t in tests:
    def genre_loss(arm):
        r = genre[t['source'], t['model'], t['objective'], arm]
        metric = t['metric']
        if metric == 'no_immediate':
            return float(r['new']) + float(r['nonadjacent'])
        return float(r[metric])
    estimate = genre_loss(t['reference']) - genre_loss(t['candidate'])
    assert abs(estimate - float(t['mean'])) < 1e-10
    if int(t['decision']):
        check(t, estimate)
        assert float(t['equal_cluster']) * int(t['decision']) > 0
    else:
        assert not (float(t['low']) > 0 and float(t['min_delete']) > 0
                    and int(t['positive']) >= 13 and float(t['equal_cluster']) > 0)
        assert not (float(t['high']) < 0 and float(t['max_delete']) < 0
                    and int(t['positive']) <= 3 and float(t['equal_cluster']) < 0)
print("meantransfer", len(tests), "estimates and flags checked")

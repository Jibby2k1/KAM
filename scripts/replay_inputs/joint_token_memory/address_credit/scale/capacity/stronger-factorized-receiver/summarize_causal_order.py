"""Verify the order replay and remove held window and grouping records."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import random

DOSES = ("0.25", "1.0")
LAYOUTS = ("pooled", "pooled-pos", "ordered", "token", "token-bag")
DRAWS = 10000


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def grouped_comparisons(scores, groups, positions):
    rng = random.Random(314993)
    counts = Counter(groups)
    hosts = sorted(counts)
    sampled = [rng.choices(hosts, k=len(hosts)) for _ in range(DRAWS)]
    denominators = [positions*sum(counts[h] for h in draw) for draw in sampled]
    output = {}
    for layout in LAYOUTS:
        for dose in DOSES:
            candidate = f"{layout}/{dose}"
            refs = ("short/0.0", f"uniform/{dose}", f"{layout}-shuffle/{dose}")
            if layout in ("ordered", "token", "token-bag"):
                refs += (f"pooled/{dose}", f"pooled-pos/{dose}")
            for ref in refs:
                by_host = dict.fromkeys(hosts, 0.0)
                for g, x, y in zip(groups, scores[ref]["totals"], scores[candidate]["totals"]):
                    by_host[g] += x-y
                draws = sorted(sum(by_host[h] for h in draw)/n for draw,n in zip(sampled,denominators))
                output[f"{ref} minus {candidate}"] = {
                    "gain": sum(by_host.values())/(len(groups)*positions),
                    "interval": [draws[249], draws[9749]],
                }
    return output


def responsive_intervals(intervention, groups):
    rng = random.Random(959531)
    counts = Counter()
    sums = {k:Counter() for k in ("ordered", "token")}
    for i, group in enumerate(groups):
        counts[group] += intervention["responsive_count"][i]
        for layout in sums:
            sums[layout][group] += intervention[f"{layout}/responsive_cosine_sum"][i]
    hosts = sorted(counts)
    draws = {k:[] for k in sums}
    for _ in range(DRAWS):
        sampled = rng.choices(hosts, k=len(hosts))
        n = sum(counts[h] for h in sampled)
        if n:
            for k in draws:
                draws[k].append(sum(sums[k][h] for h in sampled)/n)
    return {k: [sorted(v)[int(q*(len(v)-1))] for q in (0.025,.975)]
            for k,v in draws.items()}


def audit(root, path):
    data = json.loads(path.read_text())
    assert data["code"] == sha(root/"trace_causal_order.py")
    assert data["protocol"] == sha(root/"CAUSAL_MEMORY_IDENTIFIABILITY.md")
    assert data["source"] == "archival-validation" and data["rank"] == 32
    assert data["training"] == 65536 and data["targets"] == 16384
    groups = data["group"]
    assert len(groups) == 128 and len(set(groups)) == 113
    n = data["targets"]//len(groups)
    scores = data["scores"]
    for row in scores.values():
        assert len(row["totals"]) == len(groups) and all(map(isfinite,row["totals"]))
        assert isclose(row["nll"], sum(row["totals"])/data["targets"], abs_tol=1e-12)
    comparisons = grouped_comparisons(scores, groups, n)
    accepted = [
        layout for layout in ("ordered","token")
        if all(comparisons[f"{ref} minus {layout}/{dose}"]["interval"][0] > 0
               for dose in DOSES for ref in ("short/0.0",f"pooled/{dose}",f"pooled-pos/{dose}"))
    ]
    intervention = data["intervention"]
    assert all(len(v)==len(groups) and all(map(isfinite,v)) for v in intervention.values())
    total_responsive = sum(intervention["responsive_count"])
    assert 0 < total_responsive <= data["targets"]
    summary = {k:sum(v)/len(v) for k,v in intervention.items()
               if k.endswith(("length", "cosine")) or k.startswith("teacher")}
    for layout in LAYOUTS:
        for field in ("length","cosine"):
            key = f"{layout}/responsive_{field}"
            summary[key] = sum(intervention[f"{key}_sum"])/total_responsive
    summary["responsive_count"] = total_responsive
    metadata = {k:v for k,v in data.items() if k not in ("group","scores","intervention")}
    return dict(metadata, groups=len(set(groups)), bootstrap_draws=DRAWS, comparisons=comparisons,
                raw_receipt_sha256=sha(path), accepted=accepted, intervention=summary,
                responsive_alignment_intervals=responsive_intervals(intervention, groups),
                scores={name:{k:v for k,v in row.items() if k!="totals"}
                        for name,row in scores.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(audit(a.root,a.receipt), indent=2, sort_keys=True)+"\n")

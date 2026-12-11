"""Whole-game-component bootstrap, with fixed seed and layout pairing."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

SEEDS = (731201,731211,731221)
MODES = ("protected","flash")
ORDERS = ("current_first","previous_first")
DEPTHS = ("26","28","30")


def weights(sizes):
    assert sum(sizes) == 24 and len(sizes) == 20 and min(sizes)>0
    rng = Random(371711)
    g = len(sizes)
    bag = np.array([np.bincount(rng.choices(range(g), k=g), minlength=g) for _ in range(5000)])
    rows = np.repeat(bag, sizes, axis=1)
    return rows/rows.sum(1, keepdims=True)


def matrices(rows):
    def grid(fn):
        table = np.array([[fn(game) for game in seed] for seed in rows], dtype=np.float64)
        assert table.shape == (3,24) and np.isfinite(table).all()
        return table
    data = {name:grid(lambda r:r[name]) for name in ("full","complement","final_rounding")}
    for j in DEPTHS:
        for key in rows[0][0]["interventions"][j]:
            data[f"interventions/{j}/{key}"] = grid(lambda r:r["interventions"][j][key])
        for key in ("projected","removal"):
            data[f"interventions/{j}/{key}_minus_half"] = data[f"interventions/{j}/{key}"]-.5*data["complement"]
        for key,a,b in (("removal","complement",f"interventions/{j}/without_axis"),
                        ("projected_minus_permuted",f"interventions/{j}/projected",f"interventions/{j}/permuted")):
            np.testing.assert_allclose(data[f"interventions/{j}/{key}"],data[a]-data[b],rtol=0,atol=1.e-12)
    for layer in range(24,33):
        j = str(layer)
        for key in rows[0][0]["trajectory"][j]:
            data[f"trajectory/{j}/{key}"] = grid(lambda r:r["trajectory"][j][key])
        d = lambda k: data[f"trajectory/{j}/{k}"]
        np.testing.assert_allclose(d("numerator_effect")+d("scale_effect"),d("ideal_effect"),atol=1.e-10,rtol=1.e-10)
    np.testing.assert_allclose(data["trajectory/32/ideal_effect"]+data["final_rounding"],
                               data["complement"],atol=1.e-12,rtol=0)
    return data


def summarize(data, boot):
    names = list(data)
    a = np.stack(list(data.values()),axis=2)
    means = a.mean(1)
    draws = boot @ a.mean(0)
    draws.sort(axis=0)
    result = {}
    for j, key in enumerate(names):
        path = key.split("/")
        dst = result
        for part in path[:-1]:
            dst = dst.setdefault(part,{})
        dst[path[-1]] = dict(mean=float(means[:,j].mean()),seeds=means[:,j].tolist(),
                             interval=draws[[125,4874],j].tolist())
    return result


def decide(s):
    original = s["complement"]["mean"]
    for j in DEPTHS:
        z = s["interventions"][j]
        z["recovery"] = {key:(z[key]["mean"]/original if original>0 else None)
                         for key in ("projected","removal")}
    z = s["interventions"]["28"]
    c = z["projected_minus_permuted"]
    return (original>0 and min(z["recovery"].values())>=.5 and c["mean"]>.25
            and c["interval"][0]>0 and min(c["seeds"])>0)


def main():
    parent = Path.cwd().parent/"kam-sportsett-content-v2"
    ref = json.loads((parent/"CONTENT.safe.json").read_text())
    sizes = ref["held_group_sizes"]
    inputs = sha256(Path("REWRITE_INPUT.sha256").read_bytes()).hexdigest()
    boot = weights(sizes)
    archive = [json.loads(Path(f"rewrite-{s}.private.json").read_text()) for s in SEEDS]
    assert len({r["split_sha256"] for r in archive}) == 1
    for r,s in zip(archive,SEEDS,strict=True):
        assert r["seed"] == s and r["panel"] == ref["panel"] and r["inputs"] == inputs
        assert r["held_group_sizes"] == sizes and set(r["modes"]) == set(MODES)
        assert all(len(rows)==24 and all(len(v)==2 for v in rows) for rows in r["modes"].values())
    out, cases, paired, gates = {}, {}, {}, []
    max_error = 0.
    for mode in MODES:
        out[mode] = {}
        for pos, order in enumerate(ORDERS):
            rows = [[row[pos] for row in r["modes"][mode]] for r in archive]
            cases[mode,order] = data = matrices(rows)
            s = summarize(data,boot)
            max_error = max(max_error,float(np.abs(data["final_rounding"]).max()))
            for name in ("full","complement"):
                old = ref["results"][mode][order]["24"]["effects"][name]
                for k in ("mean","interval","seeds"):
                    np.testing.assert_allclose(s[name][k],old[k],rtol=0,atol=1.e-12)
            s["passes"] = decide(s)
            gates.append(s["passes"])
            out[mode][order] = s

    def difference(left,right):
        x,y = cases[left],cases[right]
        return summarize({k:x[k]-y[k] for k in x if "/" not in k or k.startswith("interventions/")},boot)
    for mode in MODES:
        paired[mode+"/current_minus_previous_first"] = difference((mode,ORDERS[0]),(mode,ORDERS[1]))
    for order in ORDERS:
        paired[order+"/protected_minus_flash"] = difference((MODES[0],order),(MODES[1],order))
    print(json.dumps(dict(panel=ref["panel"], parent=sha256((parent/"CONTENT.safe.json").read_bytes()).hexdigest(),
                          inputs=inputs, seeds=SEEDS, fit_count=24, held_count=24, held_group_sizes=sizes,
                          split_sha256=archive[0]["split_sha256"], primary_depth=28, passes=all(gates),
                          max_abs_final_rounding=max_error, exact_replay_case_mode_order_seeds=288,
                          results=out, paired_differences=paired),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()

"""Independent high-precision check of the floating-point KL calculations."""
from decimal import Decimal as D, localcontext
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def load(name):
    return json.loads((root / name).read_text(), parse_float=D, parse_int=D)


def verify():
    panel = load("ARTICLE_CELLS.json")
    saved = load("FINITE_SHIFT_RESULTS.json")
    n = panel["counts"]
    groups = len(n[0])
    count = sum(map(sum, n))
    assert groups == 63 and count == 86961
    checks = []
    for k, rows in panel["total_gain_nats"].items():
        pooled = [[sum(row[j][i] for row in rows)/len(rows) for i in range(groups)] for j in (0, 1)]
        if k == "combined":
            assert min(pooled[0]) > 0 and max(pooled[1]) < 0
        for name, x in zip(["pooled","1101","1102","1103"],[pooled,*rows]):
            table = saved["results"][k][name]
            floor = min((a+b)/(u+v) for a,b,u,v in zip(*x,*n))
            assert floor > 0 and abs(floor-table["article"]["floor"]) < D("1e-13")
            for mode in ("joint","hit_mix"):
                z = table[mode]
                cells = list(zip(n[0]+n[1],x[0]+x[1])) if mode=="joint" else list(zip(map(sum,n),map(sum,x)))
                p = [a/count for a,_ in cells]
                g = [b/a for a,b in cells]

                def scores(t):
                    w = [a*(-t*b).exp() for a,b in zip(p,g)]
                    q = [a/sum(w) for a in w]
                    mean = sum(a*b for a,b in zip(q,g))
                    return mean, -sum(w).ln(), sum(a*(a/b).ln() for a,b in zip(q,p))

                # Dual lower bound at a positive t and primal upper bound
                # from a slightly steeper, strictly feasible tilted law.
                t = z["tilt"]
                assert t > D("1e-8")
                plus, lower, _ = scores(t-D("1e-8"))
                minus, _, upper = scores(t+D("1e-8"))
                assert plus > 0 > minus
                assert 0 < upper-lower < D("1e-8")
                assert lower-D("1e-13") <= z["kl_nats"] <= upper+D("1e-13")
                assert round(lower,6) == round(upper,6)
                checks.append(upper-lower)
    print("Checked",len(checks),"thresholds. Widest numerical bracket",f"{max(checks):.3E}","nats.")


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 58
        verify()

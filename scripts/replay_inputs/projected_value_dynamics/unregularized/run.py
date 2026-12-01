"""Test exact scalar convergence against the full parameter path under moving protection."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strength(mode,index):
    if mode=="constant":
        return .025
    power=1 if mode=="harmonic" else 2
    return .25/(index+1)**power


def trace(mode, ages):
    eta=.8
    x,y=0.,0.
    log_factor=0.
    cumulative=0.
    bound=.025 if mode=="constant" else .25
    max_error=0.
    max_protected_change=0.
    rows=[]
    tol=3e-12
    age_set=set(ages)
    for index in range(max(ages)+1):
        analytic=math.exp(log_factor)
        actual=abs(1-x)
        error=abs(analytic-actual)
        max_error=max(max_error,error)
        assert error<=tol
        assert analytic<=math.exp(-cumulative)+tol
        assert analytic>=math.exp(-cumulative/(1-bound))-tol
        if index in age_set:
            rows.append(dict(age=index,residual=actual,log_analytic_residual=log_factor,
                             value_x=x,value_y=y,cumulative_alpha=cumulative,
                             envelope_high=math.exp(-cumulative),
                             envelope_low=math.exp(-cumulative/(1-bound))))
        if index==max(ages):
            break
        alpha=strength(mode,index)
        ux=math.sqrt(alpha/eta)
        uy=math.sqrt(1-alpha/eta)
        move=eta*(1-x)*ux
        dx,dy=move*ux,move*uy
        x+=dx
        y+=dy
        max_protected_change=max(max_protected_change,abs(-uy*dx+ux*dy))
        assert max_protected_change<=tol
        log_factor+=math.log1p(-alpha)
        cumulative+=alpha
    assert all(row["value_y"]>=0 for row in rows)
    assert all(a["value_y"]<=b["value_y"] for a,b in zip(rows,rows[1:]))
    return dict(rows=rows,max_absolute_error=max_error,max_protected_step_error=max_protected_change)


def main(output):
    work=Path(__file__).resolve().parent
    lock_path=work/"lock.json"
    plan_path=work/"protocol.json"
    locks=json.loads(lock_path.read_bytes())
    assert locks["protocol_sha256"]==digest(plan_path) and locks["code_sha256"]==digest(Path(__file__))
    plan=json.loads(plan_path.read_bytes())
    results={arm:trace(arm,plan["ages"]) for arm in ("constant","harmonic","summable")}
    c=results["constant"]["rows"]
    h=results["harmonic"]["rows"]
    s=results["summable"]["rows"]
    assert c[-1]["value_y"]-c[-2]["value_y"]<1e-8
    assert h[-1]["value_y"]>h[-2]["value_y"]*1.5 and h[-1]["residual"]<h[-2]["residual"]
    assert s[-1]["residual"]>math.exp(-.5/.75) and s[-1]["value_y"]>s[-2]["value_y"]
    report=dict(lock_sha256=digest(lock_path),results=results,total_updates=3*max(plan["ages"]))
    with output.open("x") as handle:
        handle.write(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print(json.dumps({arm:stats["rows"][-1] for arm,stats in results.items()},sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

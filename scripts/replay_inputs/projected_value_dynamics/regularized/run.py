"""Compare sign-balanced and monotone protected schedules under a common regularized loss."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update_profile(penalty, alternating, end, ages):
    eta=.8
    values=[0.,0.]
    initial_ratio=math.sqrt(.25/(eta-.25))
    monotone_floor=None if penalty==0 else 1-initial_ratio/math.sqrt(penalty)
    last_value=.5
    last_invariant=1.
    path=[]
    max_step_error=0.
    for age in range(end+1):
        strength=.25/(age+1)
        px=math.sqrt(strength/eta)
        py=math.sqrt(1-strength/eta)
        if alternating and age%2:
            py=-py
        eps=1-values[0]
        y=values[1]
        loss=.5*(eps*eps+penalty*y*y)
        assert loss<=last_value+2e-15
        last_value=loss
        invariant=eps+(px/py)*y
        if not alternating:
            assert eps>=0 and y>=0 and invariant<=last_invariant+2e-12
            if penalty>0:
                assert invariant>=monotone_floor-2e-12
            last_invariant=invariant
        if age in ages:
            path.append(dict(age=age,residual=abs(eps),nuisance_value=y,objective=loss,
                             local_invariant=invariant,nuisance_norm=abs(y)))
        if age==end:
            break
        scalar=eta*(eps*px-penalty*y*py)
        dx,dy=scalar*px,scalar*py
        max_step_error=max(max_step_error,abs(-py*dx+px*dy))
        values[0]+=dx
        values[1]+=dy
    assert max_step_error<2e-15
    return dict(path=path,monotone_floor=monotone_floor,max_step_old_error=max_step_error)


def main(out):
    root=Path(__file__).resolve().parent
    plan_file=root/"protocol.json"
    lock_file=root/"lock.json"
    lock=json.loads(lock_file.read_bytes())
    assert lock["protocol_sha256"]==digest(plan_file) and lock["code_sha256"]==digest(Path(__file__))
    plan=json.loads(plan_file.read_bytes())
    rows={}
    for penalty in (0,.05,.2,.4,.6):
        rows[str(penalty)]={sign:update_profile(penalty,sign=="alternating",plan["steps"],set(plan["ages"]))
                            for sign in ("monotone","alternating")}
    assert ([r["residual"] for r in rows["0"]["monotone"]["path"]] ==
            [r["residual"] for r in rows["0"]["alternating"]["path"]])
    primary=rows["0.6"]
    one=primary["monotone"]["path"][-1]
    two=primary["alternating"]["path"][-1]
    assert one["residual"]>primary["monotone"]["monotone_floor"]
    assert two["residual"]<one["residual"]/2
    assert two["residual"]<primary["alternating"]["path"][-2]["residual"]
    result=dict(lock_sha256=digest(lock_file),rows=rows,passed=True,
                matched_effective_strengths=plan["steps"],scope="generated fixed objective")
    with out.open("x") as handle:
        handle.write(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({tag:{mode:row["path"][-1] for mode,row in values.items()}
                      for tag,values in rows.items()},sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

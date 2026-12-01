"""Replay historical and live score drift under scheduled changes to an old read."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

import numpy as np


ARMS = ("native", "current", "historical", "joint", "joint_transport")
TOL = 2e-12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(seed, overlap, angle, kind, step_count):
    generator=np.random.default_rng(seed)
    frame=np.linalg.qr(generator.normal(size=(64,4)))[0].T
    c0,x,y,outside=frame
    initial=generator.normal(size=64)
    phase=generator.uniform(-np.pi,np.pi)
    direction=generator.uniform(-np.pi,np.pi)
    omega=generator.uniform(.055,.095)
    ages=np.arange(step_count+1)
    phases=phase+omega*ages if kind=="precess" else np.full(len(ages),phase)
    angle_path=angle*np.minimum(ages/32,1)
    transverse=np.cos(phases)[:,None]*x+np.sin(phases)[:,None]*y
    historical=c0
    references=np.cos(angle_path)[:,None]*c0+np.sin(angle_path)[:,None]*transverse
    new=overlap*c0+np.sqrt(1-overlap**2)*(.8*(np.cos(direction)*x+np.sin(direction)*y)+.6*outside)
    assert np.max(np.abs(np.linalg.norm(references,axis=1)-1))<TOL
    assert abs(new@new-1)<TOL and abs(historical@new-overlap)<TOL
    return initial,historical,references,new,transverse


def run_current_fixture(initial,historical,refs,new,transverse,arm):
    values=initial.copy()
    target=new@initial+1
    fixed_total=0.0
    dynamic_total=0.0
    fixed_budget=0.0
    dynamic_budget=0.0
    path_norm=0.0
    transport_norm=0.0
    historic_drift=0.0
    live_weight_drift=0.0
    travel_rate=0.0
    largest_check=0.0
    first=None
    last_error=1.
    freeze_fixed=arm in ("historical","joint","joint_transport")
    freeze_current=arm in ("current","joint","joint_transport")
    for age,(current,next_read,axis) in enumerate(zip(refs[:-1],refs[1:],transverse)):
        working=values
        transport=np.zeros_like(working)
        angle_active=np.linalg.norm(current-historical)>1e-14
        if arm=="joint_transport" and angle_active:
            defined=current@axis
            transport=-((current@(values-initial))/defined)*axis
            working=values+transport
            assert abs(current@(working-initial))<TOL
            assert abs(historical@transport)<TOL
        residual=new@working-target
        direction=new.copy()
        if arm=="current":
            direction-=current*(current@new)
        if freeze_fixed:
            direction-=historical*(historical@new)
            if freeze_current and angle_active:
                direction-=axis*(axis@new)
        gradient=-.8*residual*direction
        if freeze_current:
            assert abs(current@gradient)<TOL
        if freeze_fixed:
            assert abs(historical@gradient)<TOL
        start_value=values
        values=working+gradient
        delta=values-start_value
        assert abs(new@values-target-residual*(1-.8*(new@direction)))<TOL
        new_error=abs(new@values-target)
        if first is None and new_error<=.01:
            first=age+1
        last_error=new_error
        fixed_total+=(historical-current)@delta+current@delta
        dynamic_total+=current@delta+(next_read-current)@values
        delta_norm=np.linalg.norm(delta)
        fixed_budget+=np.linalg.norm(historical-current)*delta_norm+abs(current@delta)
        dynamic_budget+=abs(current@delta)+np.linalg.norm(next_read-current)*np.linalg.norm(values)
        path_norm+=delta_norm
        transport_norm+=np.linalg.norm(transport)
        historic_endpoint=historical@(values-initial)
        live_endpoint=next_read@values-historical@initial
        live_relative=next_read@(values-initial)
        historic_drift=max(historic_drift,abs(historic_endpoint))
        live_weight_drift=max(live_weight_drift,abs(live_relative))
        travel_rate=max(travel_rate,abs((next_read-historical)@initial))
        largest_check=max(largest_check,abs(fixed_total-historic_endpoint),abs(dynamic_total-live_endpoint),
                          abs(live_endpoint-live_relative-(next_read-historical)@initial))
        assert abs(historic_endpoint)<=fixed_budget+TOL and abs(live_endpoint)<=dynamic_budget+TOL
        if freeze_fixed:
            assert abs(historic_endpoint)<TOL
    assert largest_check<TOL
    return dict(steps_to_first_one_percent=first,last_residual=last_error,historical_max=historic_drift,
                live_weight_max=live_weight_drift,pure_read_travel_max=travel_rate,
                fixed_endpoint=historic_endpoint,live_endpoint=live_endpoint,
                fixed_upper_bound=fixed_budget,dynamic_upper_bound=dynamic_budget,
                displacement_path_norm=path_norm,transport_path_norm=transport_norm,
                telescope_max_error=largest_check)


def check_example():
    entry=np.array([0.,0.])
    first_read=np.array([1.,0.])
    second_read=np.array([0.,1.])
    first_update=np.array([0.,1.])
    second_update=np.array([1.,0.])
    assert first_read@first_update==second_read@second_update==0
    reach=entry+first_update+second_update
    assert first_read@reach-first_read@entry==second_read@reach-first_read@entry==1


def main(output):
    work=Path(__file__).resolve().parent
    plan_path=work/"protocol.json"
    lock=work/"lock.json"
    pins=json.loads(lock.read_bytes())
    assert pins["protocol_sha256"]==digest(plan_path) and pins["runner_sha256"]==digest(Path(__file__))
    plan=json.loads(plan_path.read_bytes())
    check_example()
    rows=[]
    summaries=[]
    for overlap,angle,kind in itertools.product(plan["overlaps"],plan["angles"],plan["paths"]):
        for seed in plan["seeds"]:
            data=fixture(seed,overlap,angle,kind,plan["steps"])
            for arm in ARMS:
                receipt=run_current_fixture(*data,arm)
                rows.append(dict(seed=seed,overlap=overlap,angle=angle,path=kind,arm=arm,**receipt))
        for arm in ARMS:
            scope=[row for row in rows if (row["overlap"],row["angle"],row["path"],row["arm"])==(overlap,angle,kind,arm)]
            steps=[row["steps_to_first_one_percent"] for row in scope]
            summaries.append(dict(overlap=overlap,angle=angle,path=kind,arm=arm,
                                  resolved=len([step for step in steps if step is not None]),
                                  updates_median=median(step if step is not None else plan["steps"]+1 for step in steps),
                                  historical_max_median=median(row["historical_max"] for row in scope),
                                  live_weight_max_median=median(row["live_weight_max"] for row in scope),
                                  transport_path_norm_median=median(row["transport_path_norm"] for row in scope)))
    main_scope={summary["arm"]:summary for summary in summaries
                if (summary["overlap"],summary["angle"],summary["path"])==(.875,.2,"precess")}
    decision=bool(main_scope["current"]["historical_max_median"]>=.02 and main_scope["joint"]["historical_max_median"]<TOL)
    with output.open("x") as file:
        file.write(json.dumps(dict(lock_sha256=digest(lock),records=rows,summaries=summaries,primary_pass=decision),
                              sort_keys=True,indent=2)+"\n")
    print(json.dumps(dict(primary_pass=decision,selected=main_scope,rows=len(rows)),sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

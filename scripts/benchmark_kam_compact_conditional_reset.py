#!/usr/bin/env python3
"""Profile an exact compact implementation of the frozen conditional reset rule."""

import argparse
from hashlib import sha256
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np

from kam_math_kl_protocol import write_json
from kam_prequential_conditional_reset import COOLDOWN,N,ALPHA,PENALTY,draw,reset,signature
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-compact-conditional-reset-v1"


def compact(tokens,window,trigger):
    rows,steps = tokens.shape
    if steps>np.iinfo(np.int16).max:
        raise ValueError("This profiled representation stores exact signed 16-bit counts")
    ref = np.arange(rows)
    stable = np.zeros((rows,N,N),dtype=np.int16)
    recent = np.zeros_like(stable)
    stable_total = np.zeros((rows,N),dtype=np.int16)
    recent_total = np.zeros_like(stable_total)
    decisions = np.zeros((rows,steps),dtype=bool)
    output = np.empty((rows,steps,N))
    alarm = np.zeros(rows)
    last_reset = np.full(rows,-COOLDOWN)
    for t,current in enumerate(tokens.T):
        row = stable[ref,current]+ALPHA
        p = row/(stable_total[ref,current,None]+N*ALPHA)
        output[:,t] = p
        if t+1==steps:
            break
        following = tokens[:,t+1]
        fast = (recent[ref,current,following]+ALPHA)/(recent_total[ref,current]+N*ALPHA)
        evidence = np.log(fast)-np.log(p[ref,following])-PENALTY
        alarm = np.maximum(0.,alarm+evidence)
        stable[ref,current,following] += 1
        stable_total[ref,current] += 1
        recent[ref,current,following] += 1
        recent_total[ref,current] += 1
        if t>=window:
            departed = tokens[:,t-window]
            recent[ref,departed,tokens[:,t-window+1]] -= 1
            recent_total[ref,departed] -= 1
        switched = (alarm>=trigger)&(t+1-last_reset>=COOLDOWN)
        stable[switched] = recent[switched]
        stable_total[switched] = recent_total[switched]
        alarm[switched] = 0.
        decisions[:,t+1] = switched
        last_reset[switched] = t+1
    return output,decisions


def main(parent,output):
    plan = read(parent)
    selection = plan["selection"]
    window,trigger = selection["window"],selection["trigger"]
    first = 2*N*N*8
    compressed = 2*N*N*2+2*N*2
    rng = np.random.default_rng(137529)
    summary = {}
    for split in ("test","gradual"):
        batch = draw(split)
        assert signature(batch)==plan["split_pins"][split]
        tokens = batch[0][:,:-1]
        baseline, alarms = reset(tokens,window,trigger)
        prediction, decisions = compact(tokens,window,trigger)
        assert np.array_equal(baseline,prediction) and np.array_equal(alarms,decisions)
        samples = []
        for _ in range(11):
            costs = {}
            for label in rng.permutation(("original","compact")):
                tick = perf_counter()
                _,_ = (compact if label=="compact" else reset)(tokens,window,trigger)
                costs[label] = perf_counter()-tick
            samples.append(costs)
        ratios = [1-r["compact"]/r["original"] for r in samples]
        draws = rng.integers(len(ratios),size=(6000,len(ratios)))
        summary[split] = {"paired_median_saving":median(ratios),
                          "ci95":np.quantile(np.median(np.asarray(ratios)[draws],axis=1),[.025,.975]).tolist(),
                          "ms_by_arm":{m:1000*median(row[m] for row in samples) for m in ("original","compact")},
                          "paired_replays":len(samples),"rows":len(tokens),"output_and_reset_bitwise":True}
    write_json(output,{"protocol":PROTOCOL,"parent_manifest_sha256":sha256(parent.read_bytes()).hexdigest(),
                       "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"selection":selection,
                       "scope":"same batched 256-step predictions, including output allocation",
                       "count_state_bytes":{"original":first,"compact":compressed},
                       "exact_on_fixed_panels":True,"numpy":np.__version__,"platform":platform.platform(),
                       "result":summary})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    main(a.parent,a.output)

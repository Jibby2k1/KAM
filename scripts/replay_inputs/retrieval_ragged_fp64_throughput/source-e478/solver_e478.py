"""Full matched FP64 host solver using the E473 scoring callback."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import minimize
import torch

from bench_e473 import error, grouped, require
from objective_e465 import RIDGE, SCALE, evaluate, independent, layout, pack, source, sync, upload

LANES = ("source_chunk_max", "grouped_by_length")
SIZES = (1024, 5600)
CALLS = 96
BOUND = 1e-6


class SolverLimit(Exception):
    def __init__(self, status):
        self.status = status


def solve(query, packed, dimension, device):
    history = []
    best = None

    def checkpoint(x):
        nonlocal best
        if len(history) >= CALLS:
            raise SolverLimit("max-evaluations")
        w = x.reshape(dimension, dimension)
        loss, grad, elapsed = evaluate(query, packed, w, device)
        flat_gradient = grad.ravel()
        gap = float(np.dot(flat_gradient, flat_gradient) / (2*RIDGE))
        history.append((loss, gap, elapsed))
        if best is None or loss < best[0]:
            best = (loss, w.copy())
        if gap <= BOUND:
            best = (loss, w.copy())
            raise SolverLimit("gradient-bound")
        return loss, flat_gradient

    sync(device)
    began = perf_counter()
    try:
        scipy = minimize(checkpoint, np.zeros(dimension**2, dtype=np.float64), method="L-BFGS-B", jac=True,
                         options={"maxfun":CALLS, "maxiter":CALLS, "maxcor":10, "ftol":0., "gtol":0., "maxls":20})
        status = f"scipy-status-{scipy.status}"
    except SolverLimit as done:
        status = done.status
    sync(device)
    wall = perf_counter() - began
    require(best is not None and all(np.isfinite(m).all() for m in best) and history,
            "e478-full-finite-solver-return")
    return {"model": best[1], "loss": best[0], "history": history, "wall_s": wall, "stop": status}


def audited(src, matrix):
    losses = []
    means = np.empty_like(src.query)
    for i, (a, b) in enumerate(zip(src.offsets[:-1], src.offsets[1:], strict=True)):
        keys = src.key[a:b]
        z = src.anchor[a:b] + SCALE * ((src.query[i] @ matrix) @ keys.T)
        peak = float(z.max())
        weights = np.exp(z - peak)
        total = float(weights.sum())
        oracle = src.mass[a:b]
        losses.append(peak + math.log(total) - float(oracle @ z))
        means[i] = (weights @ keys)/total - oracle @ keys
    loss = math.fsum(losses) / src.n + RIDGE*np.vdot(matrix,matrix)/2
    grad = (SCALE/src.n)*(src.query.T@means) + RIDGE*matrix
    return float(loss), grad


def runs(src, device, samples=6):
    query = torch.from_numpy(src.query).to(device)
    prepared, setup = {}, {}
    for mode in LANES:
        t0 = perf_counter()
        batches = grouped(src.width) if mode == LANES[1] else layout(src.width, mode)
        host = pack(src,batches)
        t1 = perf_counter()
        prepared[mode] = upload(host,device)
        sync(device)
        t2 = perf_counter()
        setup[mode] = {"packing_s":t1-t0, "initial_upload_s":t2-t1,
                       "batches":len(batches), "packed_host_bytes":sum(x.nbytes for x in host)}
        del host
    for mode in LANES:
        solve(query,prepared[mode],src.d,device)
    results = {mode:[] for mode in LANES}
    for j in range(samples):
        for mode in (LANES if j%2==0 else LANES[::-1]):
            results[mode].append(solve(query,prepared[mode],src.d,device))
    pair_receipts = []
    for first, second in zip(*(results[mode] for mode in LANES), strict=True):
        distance = float(np.linalg.norm(first["model"] - second["model"]))
        same_calls = len(first["history"]) == len(second["history"])
        drift = max(abs(a[0]-b[0]) for a,b in zip(first["history"],second["history"],strict=True)) if same_calls else None
        require(distance <= 5e-5 and abs(first["loss"]-second["loss"])<=2e-9 and
                first["stop"] == second["stop"] == "gradient-bound", "e478-matched-terminal-point-or-solver-gate")
        pair_receipts.append({"same_call_count":same_calls,"historical_max_absolute_loss_drift":drift,
                              "absolute_final_loss_drift":abs(first["loss"]-second["loss"]),
                              "final_parameter_l2_distance":distance})
    numerical={}
    # Audit the terminal optimizer state from every paired solve outside all timing brackets.
    for mode in LANES:
        numerical[mode]=[]
        for run in results[mode]:
            loss, gradient = audited(src,run["model"])
            g = float(np.linalg.norm(gradient))
            require(abs(loss-run["loss"]) <= 3e-11 and g*g/(2*RIDGE) <= 1.001*BOUND, "e478-independent-gradient-and-loss-certificate")
            numerical[mode].append({"independent_final_loss":loss,"independent_gradient_norm":g,"independent_gap_bound":g*g/(2*RIDGE)})
    out = {}
    for mode in LANES:
        ll = results[mode]
        t = [x["wall_s"] for x in ll]
        m = median(t)
        out[mode] = {"times_s":t,"median_s":m,"normalized_mad":median(abs(x-m) for x in t)/m,
                     "calls":[len(x["history"]) for x in ll],"loss_histories":[[a[0] for a in x["history"]] for x in ll],
                     "stop":[x["stop"] for x in ll], "callbacks_s":[sum(a[2] for a in x["history"]) for x in ll]}
    ratios = [a/b for a,b in zip(out[LANES[0]]["times_s"],out[LANES[1]]["times_s"],strict=True)]
    fast = sum(r>1. for r in ratios)
    return {"rows":src.n,"candidate_occurrences":len(src.key),"source_sha256":src.pin(),"setup":setup,"solver":out,
            "pairs":pair_receipts,"independent_certificates":numerical,"median_paired_speedup":median(ratios),"wins":fast,
            "physical_gate":median(ratios)>=1.5 and fast>=5 and max(out[m]["normalized_mad"] for m in LANES)<=.10}


def fixtures():
    tiny = source(16,12)
    want = independent(tiny,tiny.matrix)
    parity = error(audited(tiny,tiny.matrix),want)
    checked = runs(tiny,"cpu",samples=1)
    return {"per_list_parity":parity,
            "one_paired_solver_terminates":checked["pairs"][0]["same_call_count"],
            "accepted_gradient_bounds": all(x[0]["independent_gap_bound"] <= 1.001*BOUND
                                             for x in checked["independent_certificates"].values())}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fixture-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    checks=fixtures()
    phases=[]
    gpu_name=None
    if not a.fixture_only:
        require(torch.cuda.is_available() and torch.cuda.device_count()==1
                and "RTX PRO 6000" in torch.cuda.get_device_name(0), "e478-only-one-authorized-gpu")
        gpu_name=torch.cuda.get_device_name(0)
        for n in SIZES:
            torch.cuda.empty_cache()
            phases.append(runs(source(n),"cuda"))
    content={"study":"kam-e478-generated-complete-FP64-callback-solver-v1","generated_only":True,
             "protocol_sha256":sha256(Path(__file__).with_name("PROSPECTIVE_E478.md").read_bytes()).hexdigest(),
             "device":gpu_name,"torch":str(torch.__version__),"numpy":np.__version__,"scipy":scipy_version,
             "fixture":checks,"phases":phases}
    raw=(json.dumps(content,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    fd=os.open(a.output,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as output:
        output.write(raw)
    print(sha256(raw).hexdigest())


if __name__=="__main__":
    main()

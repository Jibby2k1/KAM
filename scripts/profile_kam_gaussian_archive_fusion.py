#!/usr/bin/env python3
"""Replay the fixed E022 Gaussian archive blend through three exact CPU paths."""

import argparse
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import kam_prequential_gaussian_backoff as base

PROTOCOL = "kam-ld12-gaussian-fused-archive-replay-v1"
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"results/general_benchmarks_evidence_loss"
SOURCE_STEM = "ld-gaussian-archive-backoff"
ARMS = ("staged", "fused_dense", "fused_occupied")
BATCHES = (1, 32, 1024)
REPEATS = 7
SHARE, TOLERANCE = .04, 2e-11
LOG_SHARE = np.log(.5*SHARE)
LOG_KEEP = np.log1p(-SHARE)


def staged(x, y):
    p = base.stationary(x,y)
    q, alarms, reuses = base.dispatch(x,y,base.CAPACITY)
    return base.blend(p,q,SHARE), alarms, reuses, None


def choose_snapshot(book, has_snapshot, old_evidence, tail, compact):
    """Check only eligible archive evidence, with the reference first-slot tie rule."""
    count, slots = has_snapshot.shape
    if compact:
        row, slot = np.nonzero(has_snapshot)
        score = np.full((count,slots),-np.inf)
        if len(row):
            score[row,slot] = base.evidence(book[row,slot]+tail[row])-old_evidence[row,slot]
        solved = len(row)
    else:
        score = base.evidence(book+tail[:,None])-np.where(has_snapshot,old_evidence,0.)
        score[~has_snapshot] = -np.inf
        solved = count*slots
    best = score.argmax(1)
    reuse = score[np.arange(count),best]>base.evidence(tail)
    response = tail.copy()
    response[reuse] = book[np.flatnonzero(reuse),best[reuse]]+tail[reuse]
    return response, best, reuse, solved


def fused(x, y, compact, track_candidates=False):
    n, width = y.shape
    mean, logp = np.empty_like(y), np.empty_like(y)
    alarms, reused = np.zeros_like(y,dtype=bool), np.zeros_like(y,dtype=bool)
    stable, reset, recent, active = (base.prior(n) for _ in range(4))
    window, active_stats = (np.zeros((n,base.STAT_WIDTH)) for _ in range(2))
    ring = np.empty((base.WINDOW,n,base.D+1))
    detector = np.zeros(n)
    last_alarm = np.full(n,-base.WINDOW,dtype=np.int16)
    archive = np.zeros((n,base.CAPACITY,base.STAT_WIDTH))
    archive_evidence = np.empty((n,base.CAPACITY))
    occupied = np.zeros((n,base.CAPACITY),dtype=bool)
    next_slot = np.zeros(n,dtype=np.uint8)
    odds = np.zeros(n)
    candidate_rows, occupied_rows = 0, 0
    for t in range(width):
        xx, yy = x[:,t], y[:,t]
        stable_proj, active_proj = base.project(stable,xx), base.project(active,xx)
        reset_proj, recent_proj = base.project(reset,xx), base.project(recent,xx)
        s, ls = base.predict(stable_proj,yy)
        a, la = base.predict(active_proj,yy)
        _, reset_logp = base.predict(reset_proj,yy)
        _, recent_logp = base.predict(recent_proj,yy)
        log_a = np.logaddexp(LOG_KEEP-np.logaddexp(0.,-odds),LOG_SHARE)
        log_s = np.logaddexp(LOG_KEEP-np.logaddexp(0.,odds),LOG_SHARE)
        mean[:,t] = np.exp(log_s)*s+np.exp(log_a)*a
        logp[:,t] = np.logaddexp(log_s+ls,log_a+la)
        odds = log_a-log_s+la-ls

        for state, projection in ((stable,stable_proj),(reset,reset_proj),(recent,recent_proj),(active,active_proj)):
            base.update(state,projection,yy)
        added = base.stats(xx,yy)
        active_stats += added
        window += added
        cell = ring[t%base.WINDOW]
        if t >= base.WINDOW:
            old_x, old_y = cell[:,:base.D], cell[:,base.D]
            base.update(recent,base.project(recent,old_x),old_y,-1.)
            window -= base.stats(old_x,old_y)
        cell[:,:base.D], cell[:,base.D] = xx,yy
        ready = (t+1>=base.WINDOW) & (t-last_alarm>=base.WINDOW)
        detector = np.where(ready,np.maximum(0.,detector+recent_logp-reset_logp-base.PENALTY),0.)
        hit = np.flatnonzero(detector>=base.THRESHOLD)
        if not len(hit) or t+1==width:
            continue
        alarms[hit,t+1] = True
        last_alarm[hit], detector[hit] = t,0.
        tail = window[hit]
        reset[0][hit], reset[1][hit] = base.posterior(tail)
        book, live = archive[hit], occupied[hit]
        new, _, use, solved = choose_snapshot(book,live,archive_evidence[hit],tail,compact)
        reused[hit[use],t+1] = True
        if track_candidates:
            candidate_rows += solved
            occupied_rows += int(live.sum())
        saved = active_stats[hit]-tail
        assert np.all(saved[:,-1]>=0.)
        approved = saved[:,-1]>=base.MIN_STORED
        store = hit[approved]
        slot = next_slot[store]
        archive[store,slot] = saved[approved]
        archive_evidence[store,slot] = base.evidence(saved[approved])
        occupied[store,slot] = True
        next_slot[store] = (slot+1)%base.CAPACITY
        active_stats[hit] = new
        active[0][hit], active[1][hit] = base.posterior(new)
    diagnostics = ({"archive_candidate_rows_solved":candidate_rows, "occupied_candidate_rows":occupied_rows}
                   if track_candidates else None)
    return (mean,logp), alarms, reused, diagnostics


def replay(x, y, arm, track_candidates=False):
    return staged(x,y) if arm=="staged" else fused(x,y,arm=="fused_occupied",track_candidates)


def verify(reference, actual):
    forecast, alarms, reuses, _ = reference
    state, found_alarms, found_reuses, _ = actual
    np.testing.assert_array_equal(found_alarms,alarms)
    np.testing.assert_array_equal(found_reuses,reuses)
    errors = {}
    for key, a,b in zip(("conditional_mean","realized_log_density"),forecast,state,strict=True):
        np.testing.assert_allclose(a,b,rtol=0,atol=TOLERANCE)
        errors[key] = float(np.abs(b-a).max())
    return errors


def prefix_invariance(x, y, baseline, arm):
    cut = min(152,y.shape[1]-2)
    xx, yy = x.copy(), y.copy()
    xx[:,cut+1:] *= -1.
    yy[:,cut:] += .71
    target = replay(xx,yy,arm)
    assert np.array_equal(target[0][0][:,:cut+1],baseline[0][0][:,:cut+1])
    assert np.array_equal(target[0][1][:,:cut],baseline[0][1][:,:cut])
    for new, old in zip(target[1:3],baseline[1:3],strict=True):
        assert np.array_equal(new[:,:cut+1],old[:,:cut+1])
    return True


def tie_fixture():
    x = np.tile(np.eye(base.D),(8,1))
    y = x @ np.array([2.,-1.,3.,4.])
    history = base.stats(x,y).sum(0)
    assert history[-1]>=base.MIN_STORED
    tail = np.tile(base.stats(x[:base.WINDOW],y[:base.WINDOW]).sum(0),(2,1))
    book = np.zeros((2,base.CAPACITY,base.STAT_WIDTH))
    book[0,1] = book[0,3] = history
    live = book[..., -1]>0
    cached = base.evidence(book)
    full, full_slot, full_reuse, full_cost = choose_snapshot(book,live,cached,tail,False)
    sparse, sparse_slot, sparse_reuse, sparse_cost = choose_snapshot(book,live,cached,tail,True)
    assert np.array_equal(full,sparse)
    assert full_slot[0]==sparse_slot[0]==1 and full_reuse.tolist()==sparse_reuse.tolist()==[True,False]
    assert sparse_cost==2 and full_cost==2*base.CAPACITY
    empty = choose_snapshot(book[1:],live[1:],cached[1:],tail[1:],True)
    assert empty[3]==0 and not empty[2].any() and np.array_equal(empty[0],tail[1:])
    return {"two_equal_eligible_snapshot_counts":int(history[-1]),
            "first_eligible_slot_wins_real_evidence_tie":int(full_slot[0]),
            "all_empty_returns_fresh_tail_and_solves_no_candidate_rows":True}


def e022():
    paths = [SOURCE/f"{SOURCE_STEM}-{s}.json" for s in ("manifest","selection","summary")]
    hashes = {p.name:base.file_hash(p) for p in paths}
    manifest, selection, summary = map(base.read,paths)
    assert manifest["source_sha256"]==base.file_hash(Path(base.__file__))
    assert manifest["protocol"]==selection["protocol"]==summary["protocol"]==base.PROTOCOL
    assert selection["manifest_sha256"]==summary["manifest_sha256"]==hashes[paths[0].name]
    assert summary["selection_sha256"]==hashes[paths[1].name]
    assert selection["selected_hazard"]==summary["hazard"]==SHARE and tuple(manifest["test"])==base.TEST
    return manifest, summary, hashes


def freeze(work):
    old, _, previous = e022()
    work.mkdir(parents=True,exist_ok=True)
    base.write(work/"manifest.json", {"protocol":PROTOCOL,"source_sha256":base.file_hash(Path(__file__)),
        "frozen_E022_sha256":previous,"cohort_hashes":{k:old["data_sha256"][k] for k in base.TEST},
        "batches":BATCHES,"timed_repeats_each":REPEATS,"arms":ARMS,"hazard":SHARE,"absolute_tolerance":TOLERANCE,
        "comparison":"same previously frozen forecasts and decisions, with no retuning. Every batch smaller than 1,024 is the corresponding prefix of those E022 episodes.",
        "timing_scope":"single-thread synchronous median wall time. Warm all paths; per-round order independently permuted. Includes allocating forecasts and bool decisions, excludes cohort creation and parity checks.",
        "occupancy_scope":"candidate evidence solves counted in an untimed replay at alarms; caching, winner tie rule, detector, and scoring semantics shared. No performance claim outside this machine or task.",
        "buffer_scope":"peak simultaneous full float64 time-indexed mean/log-density arrays, excluding input, decisions, persistent model state, and temporary workspaces",
        "fixtures":tie_fixture()})


def benchmark(work):
    source, result, attest = e022()
    manifest = work/"manifest.json"
    lock = base.read(manifest)
    assert lock["protocol"]==PROTOCOL and lock["source_sha256"]==base.file_hash(Path(__file__))
    assert lock["frozen_E022_sha256"]==attest and lock["fixtures"]==tie_fixture()
    pools = [{k:v for k,v in row.items() if k!="filepath"} for row in threadpool_info()]
    assert pools and all(row["num_threads"]==1 for row in pools), pools
    rng = np.random.default_rng(964019)
    grid = {}
    for name in base.TEST:
        batch = base.get(name,source)
        assert base.pins(batch)==lock["cohort_hashes"][name]
        grid[name] = {}
        for n in BATCHES:
            x,y = (a[:n] for a in batch[:2])
            old, dense, compact = (replay(x,y,arm,track_candidates=True) for arm in ARMS)
            errors = {arm:verify(old,actual) for arm,actual in zip(ARMS[1:],(dense,compact),strict=True)}
            prefix = {arm:prefix_invariance(x,y,output,arm) for arm,output in zip(ARMS,(old,dense,compact),strict=True)}
            if n==BATCHES[-1]:
                known = result["continuous_synthetic_conditional_mean_mse"][name]
                measured = base.metrics(batch,old[0][0])
                for metric, per_episode in measured.items():
                    np.testing.assert_allclose(per_episode.mean(),known["means"]["blend"][metric],rtol=0,atol=TOLERANCE)
                assert int(old[1].sum())==known["counts"]["alarms"] and int(old[2].sum())==known["counts"]["stored_state_reuses"]
            assert dense[3]["archive_candidate_rows_solved"]==int(old[1].sum())*base.CAPACITY
            assert dense[3]["occupied_candidate_rows"]==compact[3]["occupied_candidate_rows"]==compact[3]["archive_candidate_rows_solved"]
            traces = {"each_FP64_array_bytes":int(old[0][0].nbytes),
                      "peak_live_full_FP64_array_count":dict(zip(ARMS,(6,2,2),strict=True)),
                      "peak_live_full_FP64_bytes":{k:int(old[0][0].nbytes*r) for k,r in zip(ARMS,(6,2,2),strict=True)}}
            decisions = {"alarms":int(old[1].sum()),"reactivations":int(old[2].sum())}
            solves = dict(zip(ARMS[1:],(dense[3],compact[3]),strict=True))
            del old,dense,compact
            times = {arm:[] for arm in ARMS}
            orders = []
            for _ in range(REPEATS):
                order = rng.permutation(ARMS).tolist()
                orders.append(order)
                for arm in order:
                    start = perf_counter()
                    finished = replay(x,y,arm)
                    times[arm].append(perf_counter()-start)
                    del finished
            meds = {arm:median(values) for arm,values in times.items()}
            grid[name][str(n)] = {"decisions":decisions,"max_forecast_error":errors,
                "exact_alarms_and_reactivations":True,"prefix_invariance":prefix,"candidate_solves":solves,
                "forecast_buffers":traces,"timing_seconds":times,"timing_order":orders,"median_wall_seconds":meds,
                "saving_vs_staged":{arm:1-meds[arm]/meds["staged"] for arm in ARMS[1:]},
                "occupied_saving_vs_dense":1-meds["fused_occupied"]/meds["fused_dense"]}
    base.write(work/"summary.json", {"protocol":PROTOCOL,"manifest_sha256":base.file_hash(manifest),
        "results":grid,"cpu_platform":{"system":platform.system(),"machine":platform.machine(),
        "python":platform.python_version(),"numpy":np.__version__,"threadpools":pools},
        "fixtures":lock["fixtures"],"published_E022_metric_and_event_count_parity":True})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    parser.add_argument("work",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        {"freeze":freeze,"run":benchmark}[args.phase](args.work)

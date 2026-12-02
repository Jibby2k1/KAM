"""Verify E176 locks, endpoint selection, arithmetic, and held claim criteria."""
from hashlib import sha256
from math import exp, isclose
from pathlib import Path
from statistics import mean, median
import json


ROOT=Path(__file__).resolve().parent
AGES=(0,1,2,4,6,8,10,12,14,16,20,24,28,32,36,40,44,48,52,56,60,64)
SEEDS=(731201,731211,731221)
ARMS=("kam","dot")
PANELS=("new-held","old-held-wiki","old-held-code")


def digest(path):
    return sha256((ROOT/path).read_bytes()).hexdigest()


def read(path):
    return json.loads((ROOT/path).read_bytes())


def close(actual, expected, tol=8e-12):
    assert isclose(actual,expected,rel_tol=0,abs_tol=tol), (actual,expected)


def selection(refs, fits):
    all_paths=[p for seed in SEEDS for p in fits[str(seed)]["paths"].values()]
    budget=min(p["fit_s"]["64"] for p in all_paths)
    close(refs["fit_time_budget_s"],budget)
    eligible_fit, eligible_acq = [], []
    end_dev = {a:[] for a in ARMS}
    support = {a:[] for a in ARMS}
    for seed in SEEDS:
        s=str(seed)
        paths=fits[s]["paths"]
        gains={p:{i:paths[p]["new_nll"]["0"]-paths[p]["new_nll"][str(i)] for i in AGES} for p in ARMS}
        dk,dt=gains["kam"],gains["dot"]
        candidates=[(max(abs(dk[i]-.015),abs(dt[j]-.015)),abs(dk[i]-dt[j]),max(i,j),i+j,i,j)
                    for i in AGES for j in AGES
                    if abs(dk[i]-.015)<=.004 and abs(dt[j]-.015)<=.004 and abs(dk[i]-dt[j])<=.003]
        chosen=refs["matched_acquisition"][s]
        eligible_acq.append(len(candidates)>0)
        if candidates:
            winner=min(candidates)
            assert chosen==dict(zip(ARMS,winner[-2:]))
        else:
            assert chosen is None
        for arm,p in paths.items():
            g=gains[arm]
            end_dev[arm].append(g[64])
            close(refs["age64_new_dev_gain"][arm][s],g[64])
            ages=refs["matched_fit_time"][s][arm]
            tm=p["fit_s"]
            winner=max(a for a in AGES if tm[str(a)]<=budget)
            assert ages["age"]==winner
            close(ages["fit_s"],tm[str(winner)])
            close(ages["budget_fraction"],ages["fit_s"]/budget)
            eligible_fit.append(ages["budget_fraction"]>=.9)
            eligible=[(i,j) for i in AGES for j in AGES if j>i and
                      min(g[i],g[j])>=.005 and max(g[i],g[j])<=.025 and abs(g[j]-g[i])>=.004]
            cal=refs["directional_calibration"][arm]["by_seed"][s]
            assert cal["pairs"]==len(eligible)
            if eligible:
                old=lambda i:(p["wiki_nll"][str(i)]-p["wiki_nll"]["0"]+p["code_nll"][str(i)]-p["code_nll"]["0"])/2
                slope=median((old(j)-old(i))/(g[j]-g[i]) for i,j in eligible)
                close(cal["median"],slope)
                span=[g[i] for pair in eligible for i in pair]
                close(cal["support_min"],min(span))
                close(cal["support_max"],max(span))
                support[arm].append((min(span),max(span),len(eligible),slope))
    assert refs["matched_acquisition_available"]==all(eligible_acq)
    assert refs["matched_fit_time_available"]==all(eligible_fit)
    assert refs["age64_dev_competence"]==all(mean(v)>=.005 and sum(x>0 for x in v)>=2 for v in end_dev.values())
    for arm,rows in support.items():
        cal=refs["directional_calibration"][arm]
        span=[min(a for a,_,_,_ in rows),max(b for _,b,_,_ in rows)] if rows else None
        assert cal["observed_gain_range"]==span
        enough=len(rows)>=2 and sum(p for _,_,p,_ in rows)>=3 and span[0]<.015<span[1]
        assert cal["eligible"]==enough
        if enough:
            close(cal["beta"],median(k for _,_,_,k in rows))


def check_held(held, fit):
    assert held["phase"]=="held-complete-aggregate" and not held["private_row_scores_exported"]
    assert held["seeds"]==list(SEEDS) and held["arms"]==list(ARMS)
    refs=fit["selection"]
    lanes=held["lanes"]
    expected={"fixed_age64"}
    if refs["matched_acquisition_available"]:
        expected.add("matched_acquisition")
    if refs["matched_fit_time_available"]:
        expected.add("matched_fit_time")
    assert set(lanes)==expected
    for metrics in [held["untouched_absolute"],*held["fitted_absolute"].values()]:
        assert set(metrics)==set(PANELS)
        for key, n in zip(PANELS,(49152,12288,16384)):
            assert metrics[key]["targets"]==n and 0<=metrics[key]["accuracy"]<=1
            close(metrics[key]["perplexity"],exp(metrics[key]["nll"]))
    for lane, data in lanes.items():
        result=data["differences"]
        g,r=[],[]
        for j,seed in enumerate(SEEDS):
            s=str(seed)
            seed_gain, seed_old = [], []
            for k,arm in enumerate(ARMS):
                available=data["attained_budget"][s][arm]
                if lane=="fixed_age64":
                    age=64
                elif lane=="matched_acquisition":
                    age=refs[lane][s][arm]
                else:
                    age=refs[lane][s][arm]["age"]
                assert available["age"]==age and available["supervised_labels"]==age*2048
                original=held["fitted_absolute"][f"{seed}-{arm}-0"]
                updated=held["fitted_absolute"][f"{seed}-{arm}-{age}"]
                gain=original[PANELS[0]]["nll"]-updated[PANELS[0]]["nll"]
                change=mean(updated[p]["nll"]-original[p]["nll"] for p in PANELS[1:])
                close(gain,result["new_gain_by_seed_arm"][j][k])
                close(change,result["old_change_by_seed_arm"][j][k])
                seed_gain.append(gain)
                seed_old.append(change)
            g.append(seed_gain)
            r.append(seed_old)
        diff=[k-d for k,d in g]
        raw=[k-d for k,d in r]
        lo,hi=result["new_gain_kam_minus_dot_90pct"]
        equivalent=(min(map(mean,zip(*g)))>=.010 and -.005<lo<=hi<.005 and max(map(abs,diff))<=.010)
        assert result["new_gain_equivalent"]==equivalent
        close(result["new_gain_kam_minus_dot"],mean(diff))
        close(result["raw_retention_kam_minus_dot"],mean(raw))
        adjusted=result["adjusted"]
        if adjusted is None:
            assert not result["matched_gain_retention_effect"]
            continue
        assert lane=="matched_acquisition"
        values=[refs["directional_calibration"][a] for a in ARMS]
        slopes=[v["beta"] for v in values]
        assert adjusted["beta_by_arm"]==slopes
        changes=[u-v-slopes[0]*(p-.015)+slopes[1]*(q-.015) for (u,v),(p,q) in zip(r,g)]
        for actual,expected_change in zip(adjusted["by_seed_kam_minus_dot"], changes):
            close(actual,expected_change)
        delta=mean(changes)
        close(adjusted["kam_minus_dot"],delta)
        within=all(v["observed_gain_range"][0]<=row[i]<=v["observed_gain_range"][1] and .005<=row[i]<=.025
                   for row in g for i,v in enumerate(values))
        assert adjusted["actual_gains_in_calibrated_range"]==within
        lower,upper=adjusted["kam_minus_dot_95pct"]
        significant=equivalent and within and abs(delta)>=.005 and (lower>0 or upper<0) and             sum(x*delta>0 for x in changes)>=2 and delta*mean(raw)>0
        assert result["matched_gain_retention_effect"]==significant


def main():
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        pin,path=line.split("  ",1)
        assert digest(path)==pin, path
    fit=read("receipts/selection-before-held.json")
    held=read("receipts/held-aggregate.json")
    assert fit["phase"]=="locked-before-held" and not fit["held_opened"]
    assert digest("receipts/selection-before-held.json")==held["selection_sha256"]
    assert digest("receipts/admitted-data-seal.json")==held["data_sha256"]==fit["data_sha256"]
    rows={}
    for seed in SEEDS:
        key=str(seed)
        name=f"receipts/fit-seed-{seed}.json"
        assert digest(name)==fit["fit_receipt_pins"][key]
        rows[key]=read(name)
        assert rows[key]["seed"]==seed and not rows[key]["held_opened"]
    selection(fit["selection"],rows)
    check_held(held,fit)
    print("All custody pins, independent checkpoint selection, held arithmetic and registered gates verified.")


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Reconcile fixed QASPER evaluation shards against shared HiPerGator allocations."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time


SEEDS = (731201, 731211, 731221)
LIMITS = {"bala1s": 2, "uf-dsi": 8, "uf-sps": 8}
SUFFICIENCY_EXTRA = "joel.harley"
CPU_LIMITS = {"uf-dsi": 128, "uf-sps": 128, SUFFICIENCY_EXTRA: 130}
LIVE = "RUNNING,CONFIGURING,COMPLETING"
RETRY = {"NODE_FAIL", "PREEMPTED", "REQUEUED", "TIMEOUT", "BOOT_FAIL"}


@dataclass(frozen=True)
class Campaign:
    phase: str
    shards: int
    prefix: str
    script: str
    gate: str
    ledger: str
    wall: str
    minimum: str

    @property
    def names(self):
        names = {"bala1s": f"{self.prefix}-bala", "uf-dsi": f"{self.prefix}-dsi", "uf-sps": f"{self.prefix}-sps"}
        if self.prefix.startswith("kam-qs-"):
            names[SUFFICIENCY_EXTRA] = f"{self.prefix}-harley"
        return names


CAMPAIGNS = {
    "open-answer": Campaign("test", 24, "kam-qa", "qasper_open_answer.sbatch", "dev-731201.json",
                            "scheduler.json", "00:24:00", "00:12:00"),
    "abstention-dev": Campaign("dev", 8, "kam-qc-dev", "qasper_abstention.sbatch", "manifest.json",
                               "scheduler-dev.json", "00:13:00", "00:07:00"),
    "abstention-test": Campaign("test", 8, "kam-qc-test", "qasper_abstention.sbatch", "choice.json",
                                "scheduler-test.json", "00:24:00", "00:14:00"),
    "sufficiency-train": Campaign("train", 5, "kam-qs-train", "qasper_sufficiency.sbatch", "manifest.json",
                                 "scheduler-train.json", "00:12:00", "00:05:00"),
    "sufficiency-calibration": Campaign("calibration", 3, "kam-qs-cal", "qasper_sufficiency.sbatch", "manifest.json",
                                       "scheduler-calibration.json", "00:16:00", "00:08:00"),
    "sufficiency-test": Campaign("test", 6, "kam-qs-test", "qasper_sufficiency.sbatch", "choice.json",
                                "scheduler-test.json", "00:30:00", "00:14:00"),
}


def slurm(*parts):
    return subprocess.check_output(parts, text=True, timeout=18)


def gpu_count(tres):
    counts = dict(re.findall(r"(gres/gpu[^=,]*)=(\d+)", tres or ""))
    return int(counts["gres/gpu"]) if "gres/gpu" in counts else sum(map(int, counts.values()))


def queue_status(include_extra=False):
    bala = json.loads(slurm("squeue", "--json", "-A", "bala1s", "-t", LIVE))["jobs"]
    qos = "uf-dsi,uf-sps" + (f",{SUFFICIENCY_EXTRA}" if include_extra else "")
    alternatives = json.loads(slurm("squeue", "--json", f"--qos={qos}", "-t", LIVE))["jobs"]
    totals, cpus = Counter(), Counter()
    for row, account in [(r, "bala1s") for r in bala] + [(r, r["qos"]) for r in alternatives]:
        tres = row["tres_alloc_str"] or ""
        totals[account] += gpu_count(tres)
        match = re.search(r"(?:^|,)cpu=(\d+)", tres)
        cpus[account] += int(match[1]) if match else 0
    return totals, cpus


def active_shards(campaign):
    names = ",".join(campaign.names.values())
    output = slurm("squeue", "-r", "-h", "-u", os.environ["USER"], "-n", names,
                   "-t", f"PENDING,{LIVE}", "-o", "%i|%a|%T")
    visible = {}
    for line in output.splitlines():
        job, account, status = line.split("|")
        index = int(job.rsplit("_", 1)[1])
        if index in visible:
            raise RuntimeError(f"Two active Slurm tasks for array index {index}")
        visible[index] = (job, account, status)
    return visible


def completed_shards(work, campaign):
    return {i * campaign.shards + j for i, seed in enumerate(SEEDS) for j in range(campaign.shards)
            if (work / f"{campaign.phase}-{seed}-{j:02d}.json").is_file()}


def states(job):
    lines = slurm("sacct", "-X", "-n", "-P", "-j", job, "-o", "JobID,State").splitlines()
    return {ident: state.split()[0].rstrip("+") for ident, state in (line.split("|")[:2] for line in lines)}


def save(path, scheduler):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(scheduler, sort_keys=True, separators=(",", ":")) + "\n")
    temp.replace(path)


def admit(campaign, scheduler, done, active, now):
    history = {}
    for record in scheduler["submissions"]:
        for index in record["indices"]:
            history.setdefault(index, []).append(record)
    sla = {}
    blocked, ready = {}, []
    for index in range(len(SEEDS) * campaign.shards):
        if index in done or index in active:
            continue
        attempts = history.get(index, [])
        if not attempts:
            ready.append(index)
            continue
        record = attempts[-1]
        if now-record["at"] < 75:
            continue
        job = record["job"]
        if job not in sla:
            sla[job] = states(job)
        item = f"{job}_{index}"
        status = sla[job].get(item)
        if status in RETRY or item in scheduler["released"]:
            if len(attempts) < 3:
                ready.append(index)
            else:
                blocked[index] = (item, status)
        elif status is not None:
            blocked[index] = (item, status)
    return sorted(ready, key=lambda index: (-(index % campaign.shards), index)), blocked


def main(args):
    work = Path.cwd()
    campaign = CAMPAIGNS[args.study]
    path = work / campaign.ledger
    sufficiency = SUFFICIENCY_EXTRA in campaign.names
    limits = LIMITS | ({SUFFICIENCY_EXTRA: 11} if sufficiency else {})
    allocation, cpus = queue_status(sufficiency)
    active = active_shards(campaign)
    pending = Counter(account for _, account, state in active.values() if state == "PENDING")
    sibling_pending = Counter()
    if sufficiency:
        for name, item in CAMPAIGNS.items():
            if name != args.study and name.startswith("sufficiency-"):
                sibling_pending.update(account for _, account, state in active_shards(item).values()
                                       if state == "PENDING")
    occ = Counter(account for _, account, state in active.values() if state != "PENDING")
    scheduler = json.loads(path.read_bytes()) if path.exists() else {"submissions": [], "released": []}
    bala_disabled = sufficiency and (work / "control/disable-bala").is_file()
    if allocation["bala1s"] > LIMITS["bala1s"]:
        affected = sorted((job for job, account, state in active.values() if account == "bala1s"
                           and state in {"RUNNING", "CONFIGURING"}), reverse=True)
        excess = allocation["bala1s"] - LIMITS["bala1s"]
        for job in affected[:excess]:
            if job not in scheduler["released"]:
                slurm("scancel", job)
                scheduler["released"].append(job)
        if affected:
            save(path, scheduler)
    # A shard can start between the shared and per-job queries. Including both snapshots
    # prevents that race from admitting a third Bala task while two are already allocated.
    bala_spare = 0 if bala_disabled else max(0, LIMITS["bala1s"] - max(allocation["bala1s"], occ["bala1s"]))
    pending_excess = max(0, pending["bala1s"] + sibling_pending["bala1s"] - bala_spare)
    queued_bala = sorted((job for job, account, state in active.values()
                          if account == "bala1s" and state == "PENDING"), reverse=True)
    for job in queued_bala[:pending_excess]:
        if job not in scheduler["released"]:
            slurm("scancel", "--state=PENDING", job)
            scheduler["released"].append(job)
            save(path, scheduler)
    done = completed_shards(work, campaign)
    now = int(time.time())
    ready, blocked = admit(campaign, scheduler, done, active, now)
    print(json.dumps({"time": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "shared_allocated": {a: allocation[a] for a in limits}, "active": dict(occ),
                      "pending": dict(pending), "sibling_pending": dict(sibling_pending), "done": len(done), "ready": len(ready),
                      "blocked": blocked, "released": scheduler["released"]}), flush=True)
    if not args.submit or blocked or not (work / campaign.gate).is_file():
        return
    for account in ("uf-dsi", SUFFICIENCY_EXTRA, "uf-sps", "bala1s"):
        if account not in limits or (account == "bala1s" and bala_disabled):
            continue
        slots = limits[account] - max(allocation[account], occ[account])
        if account in CPU_LIMITS:
            slots = min(slots, (CPU_LIMITS[account]-cpus[account])//4)
        selected = ready[:max(0, slots-pending[account]-sibling_pending[account])]
        if not selected:
            continue
        ready = ready[len(selected):]
        log_name = "score" if args.study == "open-answer" else campaign.phase
        groups = {campaign.minimum: selected}
        if args.study == "sufficiency-test":
            previously_submitted = {i for r in scheduler["submissions"] for i in r["indices"]}
            short = [i for i in selected if i % campaign.shards < campaign.shards//2 and i not in previously_submitted]
            groups = {campaign.minimum: [i for i in selected if i not in short], "00:08:00": short}
        for minimum, indices in groups.items():
            if not indices:
                continue
            array = ",".join(map(str, sorted(indices))) + f"%{len(indices)}"
            job = slurm("sbatch", "--parsable", f"--account={account}", f"--qos={account}",
                        f"--job-name={campaign.names[account]}", f"--array={array}", f"--time={campaign.wall}",
                        f"--time-min={minimum}", f"--output={log_name}-%A_%a.out",
                        f"--error={log_name}-%A_%a.err", campaign.script, campaign.phase).strip().split(";", 1)[0]
            scheduler["submissions"].append({"at": now, "job": job, "account": account, "indices": indices,
                                             "time_minimum": minimum})
            save(path, scheduler)
            print(json.dumps({"submitted": scheduler["submissions"][-1]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--study", choices=tuple(CAMPAIGNS), default="open-answer")
    with Path(".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(parser.parse_args())

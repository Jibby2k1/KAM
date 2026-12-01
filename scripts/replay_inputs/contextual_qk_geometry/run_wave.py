"""Launch the already sealed registered fits with a fixed CPU process cap."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    session = args.session.resolve()
    session.mkdir()
    plan = read(ROOT / "protocol.json")
    arms, seeds = tuple(plan["arms"]), plan["fit"]["seeds"]
    prior = [(arm, seed) for arm in arms for seed in seeds if (work / "fits" / f"{arm}-{seed}").exists()]
    schedule = [(arms[(round_index + 2*seat) % len(arms)], seed)
                for round_index in range(len(arms)) for seat, seed in enumerate(seeds)]
    todo = [run for run in schedule if run not in prior]
    write(session / "start.json", {"start_epoch_seconds": time(), "cpu_workers": args.workers,
                                   "already_sealed": prior, "scheduled": todo,
                                   "host_load": os.getloadavg(),
                                   "concurrent_natural_model_gpu_work": True})

    def launch(job):
        arm, seed = job
        command = [sys.executable, "-B", str(ROOT / "runner.py"), "fit", "--work", str(work),
                   "--arm", arm, "--seed", str(seed)]
        start, load = time(), os.getloadavg()
        with (session / f"{arm}-{seed}.log").open("x") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"{arm} seed {seed}: exit {result.returncode}", flush=True)
        return {"arm": arm, "seed": seed, "returncode": result.returncode,
                "start_epoch_seconds": start, "end_epoch_seconds": time(),
                "host_load_start": load, "host_load_end": os.getloadavg()}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rates = list(pool.map(launch, todo))
    write(session / "finish.json", {"runs": rates, "last_host_load": os.getloadavg()})
    if any(run["returncode"] != 0 for run in rates):
        raise SystemExit("One or more registered fits failed. Inspect the per-fit logs.")


if __name__ == "__main__":
    main()

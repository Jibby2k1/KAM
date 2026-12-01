"""Launch the sealed matched rotary fits with a bounded CPU worker pool."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

ROOT=Path(__file__).resolve().parent


def write(path, payload):
    with path.open("x") as out:
        json.dump(payload,out,sort_keys=True,indent=2)
        out.write("\n")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--geometry",type=Path,required=True)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--schedule",type=Path,required=True)
    cli.add_argument("--workers",type=int,choices=(2,3),required=True)
    args=cli.parse_args()
    cfg=json.loads((ROOT/"protocol.json").read_bytes())
    work, geometry, logs = (path.resolve() for path in (args.work,args.geometry,args.schedule))
    logs.mkdir()
    schedule=[(arm,seed) for seed in cfg["seeds"] for arm in cfg["arms"]]
    jobs=[(arm,seed) for arm,seed in schedule if not (work/"fits"/f"{arm}-{seed}"/"receipt.json").is_file()]
    started=time()
    write(logs/"start.json",{"start_epoch":started,"workers":args.workers,
                            "host_load":os.getloadavg(),"fit_order":jobs})
    def run(job):
        arm,seed=job
        t,load=time(),os.getloadavg()
        command=[sys.executable,"-B",str(ROOT/"rotary_copy.py"),"fit","--geometry",str(geometry),
                 "--work",str(work),"--arm",arm,"--seed",str(seed)]
        with (logs/f"{arm}-{seed}.log").open("x") as handle:
            result=subprocess.run(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
        print(arm,seed,result.returncode,flush=True)
        return {"arm":arm,"seed":seed,"exit":result.returncode,"start_epoch":t,
                "end_epoch":time(),"load_start":load,"load_end":os.getloadavg()}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        status=list(executor.map(run,jobs))
    write(logs/"finish.json",{"fits":status,"elapsed_seconds":time()-started,"load":os.getloadavg()})
    if any(row["exit"] for row in status):
        raise SystemExit("One or more fit receipts did not close.")


if __name__=="__main__":
    main()

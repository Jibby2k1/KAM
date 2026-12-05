"""Seal the complete, independently checked twelve-worker receipt registry."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess

from native_contract import canon, owner_dir, require, write_once

STUDY="kam-georgia-cube-position-native-v1"
SOURCE="61b512d99d491f8dcd0d735750b7cb678a62deabaa8f0f9eae8a5399c45e7209"
ACCOUNTS=("uf-dsi","joel.harley","uf-dsi","joel.harley")


def collect(worker,arrays):
    owner_dir(worker)
    require(len(arrays)==4 and len(set(arrays))==4 and all(re.fullmatch(r"[1-9][0-9]*",item) for item in arrays),
            "expected four independently issued Slurm arrays")
    ordered=[line.split("\t") for line in (worker/"submissions.safe.tsv").read_text().splitlines()]
    require(ordered==[[str(i),ACCOUNTS[i],arr] for i,arr in enumerate(arrays)],"the archived shift-to-array map is different")
    entries=[]
    settled=subprocess.check_output(["sacct","-j",",".join(arrays),"-nPX","-o",
        "JobID,JobIDRaw,Account,Partition,State,ExitCode,AllocTRES"],text=True).splitlines()
    by_selector={}
    for line in settled:
        key,raw,account,partition,status,error,res=line.split("|")
        require(key not in by_selector and partition=="hpg-rtx6000" and status=="COMPLETED" and error=="0:0"
                and "gres/gpu=1" in res,"a native crossover task did not complete on the registered hardware")
        by_selector[key]=(raw,account)
    require(len(by_selector)==12,"all 12 exact completed tasks are mandatory")
    for shift,arr in enumerate(arrays):
        for shard in range(3):
            selector=f"{arr}_{shard}"
            raw,account=by_selector[selector]
            require(account==ACCOUNTS[shift],"a native rotation used a different account")
            path=worker/"results"/f"rotation-{shift}-shard-{shard}-{raw}"/"cube-worker.safe.json"
            status=path.lstat()
            require(stat.S_ISREG(status.st_mode) and stat.S_IMODE(status.st_mode)==0o600 and status.st_uid==os.getuid(),
                    "a safe worker execution receipt escaped custody")
            body=path.read_bytes()
            pin=sha256(body).hexdigest()
            require((worker/"logs"/f"{selector}.out").read_text().split()==[pin,path.name],
                    "a native receipt digest does not match the scheduler output")
            receipt=json.loads(body)
            require((receipt["phase"],receipt["shift"],receipt["shard_index"],receipt["job_id"],receipt["stage_sha256"])
                    ==(STUDY,shift,shard,raw,SOURCE),"a completed worker belongs to a different rotation")
            entries.append({"shift":shift,"shard_index":shard,"job_id":raw,"account":account,
                            "array_job_id":arr,"receipt_sha256":pin})
    require(len({row["job_id"] for row in entries})==12,"a raw worker allocation was repeated")
    return {"study":STUDY+"-registry","stage_sha256":SOURCE,"members":entries}


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--arrays",nargs=4,required=True)
    args=parser.parse_args()
    owner_dir(args.output.parent)
    record=collect(args.worker,args.arrays)
    if args.output.exists():
        require(args.output.read_bytes()==canon(record),"an existing sealed crossover registry differs")
    else:
        write_once(args.output,record)
    print(sha256(canon(record)).hexdigest())

"""Independently validate blind crossover tapes before opening the original orientation."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from statistics import fmean
import subprocess
from types import SimpleNamespace

from tokenizers import Tokenizer

from check_rotation import OLD, TOKENIZER, CONF, rotate
from native_contract import canon, owner_dir, read_json, require, signed, write_once
from position_statistics import paired_grade
import grade_georgia as reader
import reduce_georgia as reduction
import verify_georgia as verify
import verify_propagation as blind
import wire_contract

SOURCE="0f6a2a4e6f49d815adc7cf5c879bd8b9a1d1351577674651ea76ba95c1b31c03"
WORKER="kam-georgia-cube-position-native-v1"
GRADE="kam-georgia-cube-position-owner-grade-v1"
WORKER_STAGE="61b512d99d491f8dcd0d735750b7cb678a62deabaa8f0f9eae8a5399c45e7209"


def terminal(selector,job,account,partition,gpu):
    rows=subprocess.check_output(["sacct","-j",selector,"-nPX","-o","JobIDRaw,Account,Partition,State,ExitCode,AllocTRES"],
                                 text=True).splitlines()
    require(len(rows)==1,"one exact Slurm allocation is required")
    row=rows[0].split("|")
    require(row[:5]==[job,account,partition,"COMPLETED","0:0"] and
            (("gres/gpu=1" in row[5]) if gpu else ("gpu" not in row[5])), "independent Slurm allocation does not match")


def admit_tape(stage,expected,records,cases):
    path=stage/"results"/("rotation-{shift}-shard-{shard_index}-{job_id}".format(**expected))
    owner_dir(path)
    safe=read_json(path/"cube-worker.safe.json",records["receipt_sha256"],private=True)
    require(safe["study"]==reader.WORKER_STUDY and all(safe[k]==v for k,v in expected.items()) and
            safe["phase"]==WORKER and safe["owner_orientation_opened"] is False and
            safe["native_forward_count"]==9808 and safe["head_reprojection_count"]==4,
            "the native rotation receipt differs from its exact assignment")
    tape=read_json(path/"cube-tape.private.json",safe["score_tape_sha256"],private=True)
    comparable={k:v for k,v in safe.items() if k not in ("study","score_tape_sha256")}
    require(tape["study"]==reader.TAPE_STUDY and all(tape[k]==v for k,v in comparable.items())
            and set(tape)==set(comparable)|{"study","records"},"the private tape does not authenticate")
    admitted,controls=verify.verify_records(cases,tape["records"])
    require(controls==safe["fidelity"],"independent blind fidelity checks disagree")
    return admitted,safe["score_tape_sha256"]


def run(args):
    job=os.environ["SLURM_JOB_ID"]
    require(os.environ["SLURM_JOB_PARTITION"]=="hpg-default" and os.environ["SLURM_JOB_ACCOUNT"]=="uf-dsi"
            and not os.environ.get("SLURM_JOB_GPUS"),"the independent owner stage is CPU-only")
    owner_dir(args.out.parent)
    owner_dir(args.worker)
    owner_dir(args.orientation.parent)
    require(args.out.name==f"position-grade-{job}.safe.json","grade output must bind job identity")
    signed(args.worker/"SOURCE.sha256",WORKER_STAGE,bytes_out=False)
    root=Path(__file__).resolve().parent
    source=read_json(root/"row-rotation.safe.json",SOURCE)
    record=read_json(args.registry,args.registry_sha,private=True)
    require(record["study"]==WORKER+"-registry" and record["stage_sha256"]==WORKER_STAGE and
            len(record["members"])==12,"exact registered shifts and shards required")
    by_slot={(r["shift"],r["shard_index"]):r for r in record["members"]}
    require(set(by_slot)=={(i,j) for i in range(4) for j in range(3)} and
            len({row["job_id"] for row in by_slot.values()})==12,"one row rotation is unrepresented")
    blinded=read_json(args.wire,OLD,private=True)
    model=args.model_root/"model"
    signed(model/"tokenizer.json",TOKENIZER,bytes_out=False)
    signed(model/"tokenizer_config.json",CONF,bytes_out=False)
    codec=Tokenizer.from_file(str(model/"tokenizer.json"))
    records={}
    cases_by_shift={}
    receipts=[]
    for shift in range(4):
        rotated=rotate(blinded,codec,shift)
        pin=sha256(canon(rotated)).hexdigest()
        require(pin==source["rotated_token_commitments"][shift],"exact source rotation changed")
        cases=blind.wire_cases(rotated|{"study":"kam-census-texas-propagation-wire-v1"},wire_contract)
        cases_by_shift[shift]=cases
        records[shift]={}
        cohorts=blind.split_cases(cases)
        for shard,chosen in sorted(cohorts.items()):
            registry=by_slot[shift,shard]
            raw,account=registry["job_id"],registry["account"]
            require(account in {"uf-dsi","joel.harley"},"crossover must use non-Bala allocations")
            terminal(f"{registry['array_job_id']}_{shard}",raw,account,"hpg-rtx6000",True)
            expected={"phase":WORKER,"job_id":raw,"account":account,"array_job_id":registry["array_job_id"],
                      "shift":shift,"shard_index":shard,"stage_sha256":WORKER_STAGE,"wire_sha256":pin,
                      "audit_sha256":SOURCE,"original_wire_sha256":OLD}
            admitted,tape=admit_tape(args.worker,expected,registry,chosen)
            require(not records[shift].keys()&admitted.keys(),"duplicated county in rotated tapes")
            records[shift].update(admitted)
            receipts.append(registry|{"verified_tape_sha256":tape})
    ordered=sorted(records[0])
    require(len(ordered)==24 and all(set(ordered)==v.keys() for v in records.values()),
            "one rotated cohort changed its exact county denominator")

    labels=reader.owner_labels(SimpleNamespace(orientation=args.orientation,model_root=args.model_root),
                               cases_by_shift[0],[r["id"] for r in blinded["rows"]])
    raw,adjusted,stock=({identity:[None]*4 for identity in ordered} for _ in range(3))
    for shift,cases in cases_by_shift.items():
        rotated_labels={key:(*row[:4],(row[4]+shift)%4) for key,row in labels.items()}
        for case in cases:
            mapped=records[shift][case.id]
            edges,competence=reduction.project_county(case,mapped,rotated_labels)
            means={name:fmean(v["effects"]["k"] for edge in edges for v in edge[name])
                   for name in ("target","changed_nontarget")}
            slot=case.target_row
            require(adjusted[case.id][slot] is None,"a county received the same position twice")
            raw[case.id][slot]=means["target"]
            adjusted[case.id][slot]=means["target"]-means["changed_nontarget"]
            stock[case.id][slot]=competence["stock"]["both"]
    graded=paired_grade([adjusted[i] for i in ordered],[raw[i] for i in ordered],[stock[i] for i in ordered])
    report={"study":GRADE,"grade_job":job,"registered_source_sha256":SOURCE,"worker_stage_sha256":WORKER_STAGE,
            "registry_sha256":args.registry_sha,"verified_workers":receipts,
            "orientation_opened_after_all_blind_checks":True,"raw_scores_exported":False,"results":graded}
    write_once(args.out,report)
    print(sha256(canon(report)).hexdigest(),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for name in ("wire","registry","worker","orientation","model-root","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--registry-sha",required=True)
    try:
        run(parser.parse_args())
    except (OSError,RuntimeError,ValueError,TypeError,KeyError,IndexError,subprocess.CalledProcessError) as error:
        raise SystemExit(f"Native crossover grade stopped ({type(error).__name__}).") from None

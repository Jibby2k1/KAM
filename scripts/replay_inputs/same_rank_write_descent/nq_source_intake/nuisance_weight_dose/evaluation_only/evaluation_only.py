"""Owner-local coordinator for the separately released 24-article NQ evaluation."""

from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import fcntl
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from tempfile import TemporaryDirectory


ENGINEERING_CODE = "9b0a1dce849938ab022c28edc1ba1f15f6a211f9991c22fdfbd47fb1fb70466d"
ENGINEERING_ROOT = "kam_nq_nuisance_engineering_coordinator_v1.U2f6owBV"
ENGINEERING_REGISTRY = "cbb4cc48fcc034cb7c25f4e791cb7cac1a39730139de17c2e3f9de0d492b99ea"
ENGINEERING_MATERIAL = "0f4b9e2d1bea72a14aec58a6ae4d94d80421fc84c08a2c27d2d4cea643e4dfb8"
ENGINEERING_PACKET = "5550153e3ad2c55f885a24f4ef751b3db123c5176343c3eaa76137bd6fce82f7"
ENGINEERING_RELEASE = "74f6b3d3b4bb27e955a44a0c493d52fc015ad073c7e4bf185a036ffd528d7ce3"
MATERIAL_ROOT = "kam_nq_nuisance_evaluation_materialization_v1"
SOURCE = {
    "protocol_sha256": "70d97ad9bc256d49ff6290ebb7390570be642274707e6a9d7c662f08bfefbe71",
    "registration_sha256": "eb15bec46f08b76278749bc909090f10c5ce44730978863ad8dfbe56e1ff9dd5",
    "source_seal_sha256": "580052ada34bfdd38e049c89285f0b5e8304d9b987812ecf34968537298c21e8",
    "source_roster_sha256": "d8788b6c176f225842cb7f0ff43a527af1a78bc8ce28d510ffd944a3c159717d",
    "source_implementation_sha256": "c261991bb7393eb0d5c7f20be04b1905dd9c1f8c294932590f66f15476a1ff86",
    "membership_sha256": "f64f8307e8e06827c24a382d4d80620f6a37506a1c052b4e41d257a0ce8d1863",
}
ISSUE = "ae54d4d941b963a3e6911485c9aa70e1678bb447e838cb629ffe4592fa83ec97"
MATERIAL_WRAPPER = "90ad0a2dc394718daf5f38223cab64c5e4cb065a2dc41278abf3d189df54af40"
WORKER = "kam-nq-nuisance-weight-dose-evaluation-v1"
JOB_STUDY = "kam-nq-weight-dose-evaluation-submission-v1"
PREPARED = "kam-nq-weight-dose-evaluation-prepared-v1"
GRADE_JOBS = "kam-nq-nuisance-weight-dose-evaluation-jobs-v1"
MODEL = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
EDITS = tuple(f"{d}-{s}" for d in ("full","protected","sham") for s in ("plus","minus"))
JOBS = ((731201,"top4-odd","uf-dsi"),(731201,"top4-silu","joel.harley"),
        (731211,"top4-odd","joel.harley"),(731211,"top4-silu","uf-dsi"),
        (731221,"top4-odd","uf-dsi"),(731221,"top4-silu","joel.harley"))
ACCOUNTS = ("joel.harley","uf-dsi")
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_engineering(base):
    file = base/ENGINEERING_ROOT/"engineering_only.py"
    fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
                and stat.S_IMODE(info.st_mode) == 0o600 and 0 < info.st_size < 100_000,
                "the published engineering scheduler helper must be one exact owner file")
        raw = stream.read(info.st_size+1)
    require(len(raw)==info.st_size and sha256(raw).hexdigest()==ENGINEERING_CODE,"engineering scheduler source fingerprint changed")
    spec=importlib.util.spec_from_file_location("_nq_engineering_replay",file)
    module=importlib.util.module_from_spec(spec)
    exec(compile(raw,str(file),"exec"),module.__dict__)
    return module


def load_registry(stage, engineering, custody):
    path=stage/"logs/engineering-control-54278340/engineering-registry.safe.json"
    registry=custody.read_json(path,ENGINEERING_REGISTRY,limit=131072)
    require(registry["engineering_materialization_sha256"] == ENGINEERING_MATERIAL
            and registry["engineering_target_packet_sha256"] == ENGINEERING_PACKET
            and registry["engineering_source_release_sha256"] == ENGINEERING_RELEASE,
            "evaluation requires the exact independently verified eight-article engineering role")
    pins=custody.admit_engineering(registry,engineering.SCORE,stage/"results")
    require(len(pins)==6,"all six exact engineering jobs must pass before evaluation target access")
    return registry,pins


def admit_inputs(base, job, material_pin, engineering, custody, registry):
    engineering.cpu_completed(job)
    origin=base/MATERIAL_ROOT
    result=origin/"results"/f"materialized-{job}"
    require(result.resolve()==result and material_pin != ENGINEERING_MATERIAL,
            "the evaluation must be the literal separately issued role")
    for directory in (origin,origin/"source",origin/"authority",origin/"results",origin/"logs",result):
        custody.private_directory(directory)
    for file,pin in ((origin/"source/ISSUE.sha256",ISSUE),
                     (origin/"source/nuisance_evaluation_materialize.sbatch",MATERIAL_WRAPPER),
                     (origin/"source/PROSPECT.md",SOURCE["protocol_sha256"]),
                     (origin/"authority/evaluation-registration.json",SOURCE["registration_sha256"])):
        engineering.verified(file,pin)
    stdout=engineering.plain(origin/"logs"/f"{job}.out").decode("utf-8")
    require(f"{material_pin} materialization.safe.json" in stdout.splitlines(),
            "evaluation safe receipt was not committed by its exact CPU job")
    material=custody.read_json(result/"materialization.safe.json",material_pin,limit=131072)
    require(all(material.get(key)==expected for key,expected in SOURCE.items()),
            "evaluation source replay, membership or registration digest changed")
    pins=custody.admit_materialization(material,"evaluation")
    physics=custody.read_json(base/engineering.PHYSICS_CASE/"execution.safe.json",custody.PHYSICS)
    fields={"role":"evaluation","protocol_sha256":custody.PROTOCOL,"physics_sha256":custody.PHYSICS,
            "materialization_sha256":material_pin,"wire_sha256":pins[custody.FILES[0]],
            "ranges_sha256":pins[custody.FILES[1]],"owner_orientation_sha256":pins[custody.FILES[2]],
            "engineering_registry":registry}
    authority=fields | {"study":custody.PROJECTION,"worker_stage_sha256":engineering.SCORE,"owner_target_projection_authorized":True}
    root=base/engineering.SCORER_ROOT/"results"
    require(custody.admit_projection(authority,"evaluation",material,material_pin,physics,root)==pins,
            "exact engineering and represented physical dose must precede owner evaluation projection")
    return result,material,fields,authority


@contextmanager
def journal_lock(logs, job, engineering):
    path=logs/f"evaluation-control-{job}"
    path.mkdir(mode=0o700,exist_ok=True)
    engineering.mode(path,0o700,directory=True)
    lock=path/".coordination.lock"
    handle=os.open(lock,os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW,0o600)
    try:
        engineering.mode(lock,0o600)
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield path
    finally:
        os.close(handle)


def summary(fields, job, projection, target, release, engineering):
    return {"study":PREPARED,"materialization_job_id":job,"score_stage_sha256":engineering.SCORE,
            "native_wrapper_sha256":engineering.WRAPPER,"projection_authority_sha256":projection,
            "materialization_sha256":fields["materialization_sha256"],"source_release_sha256":release,
            "target_packet_sha256":target,"wire_sha256":fields["wire_sha256"],"ranges_sha256":fields["ranges_sha256"],
            "owner_orientation_sha256":fields["owner_orientation_sha256"],"physics_receipt_sha256":fields["physics_sha256"],
            "engineering_registry_sha256":ENGINEERING_REGISTRY,"allowed_role":"evaluation",
            "articles":24,"original_reserved_holdout_opened":False,"score_rows_emitted":False}


def authenticate_stage(worker, fields, rel_pin, material, engineering, custody):
    engineering.mode(worker,0o700,directory=True)
    require({path.name for path in worker.iterdir()}==engineering.WORKER_FILES,"evaluation worker must hold exactly five role inputs")
    for name in engineering.WORKER_FILES:
        engineering.mode(worker/name,0o600)
    release=custody.read_json(worker/"source-release.safe.json",rel_pin,limit=131072)
    custody.admit_release(release,"evaluation",material,fields["materialization_sha256"])
    require(all(release[key]==expected for key,expected in fields.items()),"evaluation source release does not replay exact role inputs")
    for file,key in (("materialization.safe.json","materialization_sha256"),("tokens.private.json","wire_sha256"),
                     ("ranges.private.json","ranges_sha256"),("targets.private.json","target_packet_sha256")):
        custody.read_sealed(worker/file,release[key])
    return release


def replay(stage, journal, job, fields, projection, release_pin, material, engineering, custody):
    release=authenticate_stage(stage/"evaluation-worker",fields,release_pin,material,engineering,custody)
    expected=summary(fields,job,projection,release["target_packet_sha256"],release_pin,engineering)
    require(engineering.plain(journal/"prepared.safe.json")==custody.encode(expected)+b"\n",
            "immutable prepared evaluation role differs from requested restart pins")
    return expected


def prepare(stage, journal, job, result, material, fields, authority, engineering, custody):
    projection=engineering.write_stable(journal/"projection.safe.json",authority,custody)
    worker,committed=stage/"evaluation-worker",journal/"prepared.safe.json"
    if os.path.lexists(committed):
        old=json.loads(engineering.plain(committed),object_pairs_hook=custody.unique)
        return replay(stage,journal,job,fields,projection,old["source_release_sha256"],material,engineering,custody)
    for path in (result/"worker",result/"owner"):
        custody.private_directory(path)
    wire_src,range_src,owner_src=(result/file for file in custody.FILES)
    wire_raw=custody.read_sealed(wire_src,fields["wire_sha256"])
    range_raw=custody.read_sealed(range_src,fields["ranges_sha256"])
    orientation=custody.read_json(owner_src,fields["owner_orientation_sha256"])
    wire,ranges=(json.loads(raw,object_pairs_hook=custody.unique) for raw in (wire_raw,range_raw))
    packet=custody.prepare_packet(material,fields["materialization_sha256"],wire,ranges,orientation)
    target_pin=custody.file_digest(packet)
    release=fields | {"study":custody.RELEASE,"target_packet_sha256":target_pin,"scoring_authorized":True}
    custody.admit_release(release,"evaluation",material,fields["materialization_sha256"])
    release_pin=custody.file_digest(release)
    if not os.path.lexists(worker):
        with TemporaryDirectory(prefix=".eval-blind-stage-",dir=journal) as scratch:
            pending=Path(scratch)/"evaluation-worker"
            pending.mkdir(mode=0o700)
            for name,raw in (("tokens.private.json",wire_raw),("ranges.private.json",range_raw),
                             ("materialization.safe.json",custody.read_sealed(
                                 result/"materialization.safe.json",fields["materialization_sha256"]))):
                engineering.save_raw(pending/name,raw)
            require(custody.write_once(pending/"targets.private.json",packet)==target_pin
                    and custody.write_once(pending/"source-release.safe.json",release)==release_pin,
                    "staged evaluation narrow packet does not match its committed owner projection")
            require(not os.path.lexists(worker),"protected evaluation worker unexpectedly exists")
            os.rename(pending,worker)
    result_summary=summary(fields,job,projection,target_pin,release_pin,engineering)
    authenticate_stage(worker,fields,release_pin,material,engineering,custody)
    engineering.write_stable(committed,result_summary,custody)
    return result_summary


def job_name(prepared,seed,route):
    return f"kam-nqwv-{prepared['source_release_sha256'][:20]}-{seed}-{route.removeprefix('top4-')}"


def command(prepared,seed,route,name,account,engineering):
    return ["sbatch","--parsable","--partition=hpg-rtx6000",f"--account={account}",f"--qos={account}",
            "--gres=gpu:1","--cpus-per-task=4","--mem=40G","--time=00:30:00",f"--job-name={name}",
            f"--output=logs/{name}-%j.out",f"--error=logs/{name}-%j.err",
            "weight_dose_native.sbatch","evaluation",str(seed),route,engineering.SCORE,engineering.WRAPPER,
            prepared["materialization_sha256"],prepared["source_release_sha256"]]


def has_submission(frame, identity):
    return (type(frame) is dict and set(frame)==set(identity)|{"job_id","account"}
            and all(frame[key]==value for key,value in identity.items())
            and type(frame["job_id"]) is str and JOB.fullmatch(frame["job_id"]) and frame["account"] in ACCOUNTS)


def submit_slot(stage,journal,prepared,seed,route,preferred,user,engineering,custody,*,scheduler=None,discover=None,
                clock=lambda:datetime.now(timezone.utc)):
    scheduler=engineering.checked if scheduler is None else scheduler
    discover=engineering.live_jobs if discover is None else discover
    name=job_name(prepared,seed,route)
    identity={"study":JOB_STUDY,"seed":seed,"route":route,"job_name":name,
              "source_release_sha256":prepared["source_release_sha256"]}
    intent=journal/f"{seed}-{route}.intent.safe.json"
    receipt=journal/f"{seed}-{route}.job.safe.json"
    if os.path.lexists(receipt):
        found=json.loads(engineering.plain(receipt),object_pairs_hook=custody.unique)
        require(has_submission(found,identity),"stored evaluation job does not match the exact release")
        return found
    if not os.path.lexists(intent):
        start=(clock()-timedelta(days=2)).strftime("%Y-%m-%d")
        require(not discover(name,start,user),"the scheduler already has a job with the exact unbound evaluation name")
        choices=(preferred,next(account for account in ACCOUNTS if account != preferred))
        account=None
        for candidate in choices:
            cmd=command(prepared,seed,route,name,candidate,engineering)
            try:
                scheduler([cmd[0],"--test-only",*cmd[1:]],cwd=stage)
            except ValueError:
                continue
            account=candidate
            break
        require(account is not None,"neither permitted non-Bala evaluation account passed preflight")
        engineering.write_stable(intent,identity | {"account":account,"account_search_start":start},custody)
        raw=scheduler(command(prepared,seed,route,name,account,engineering),cwd=stage)
        number=engineering.numbered_output(raw)
    else:
        prior=json.loads(engineering.plain(intent),object_pairs_hook=custody.unique)
        require(set(prior)==set(identity)|{"account","account_search_start"}
                and all(prior[key]==value for key,value in identity.items()) and prior["account"] in ACCOUNTS
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}",prior["account_search_start"]),
                "durable evaluation submission intent differs from exact release")
        account=prior["account"]
        possible=discover(name,prior["account_search_start"],user)
        require(len(possible)==1 and set(possible.values())=={account},
                "ambiguous evaluation submit intent remains sealed; do not issue a duplicate")
        number,=possible
    bound=identity | {"job_id":number,"account":account}
    engineering.write_stable(receipt,bound,custody)
    return bound


def sealed_tape_sha256(path):
    """Authenticate protected bytes in place, without reading their JSON structure."""
    fd=os.open(path,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as handle:
        info=os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid==os.geteuid() and info.st_nlink==1
                and stat.S_IMODE(info.st_mode)==0o600 and 0<info.st_size<=2*1024**2,
                "evaluation requires an exact mode-0600 bounded tape")
        digest=sha256()
        total=0
        for piece in iter(lambda:handle.read(65536),b""):
            total+=len(piece)
            digest.update(piece)
        require(total==info.st_size==os.fstat(handle.fileno()).st_size,"private tape moved during digest authentication")
    return digest.hexdigest()


def admit_safe(receipt, row, prepared, prior, engineering, custody):
    expected={"study":WORKER,"phase":"evaluation","job_id":row["job_id"],"seed":row["seed"],
              "route":row["route"],"account":row["account"],"protocol_sha256":custody.PROTOCOL,
              "stage_sha256":engineering.SCORE,"physics_receipt_sha256":custody.PHYSICS,
              "weight_tape_sha256":custody.WEIGHT_TAPE,"model_receipt_sha256":MODEL,
              "tokenizer_sha256":custody.TOKENIZER,"tokenizer_config_sha256":custody.TOKENIZER_CONFIG,
              "engineering_receipt_sha256":prior,"owner_orientation_opened":False,"independent_holdout_opened":False,
              "individual_scores_exported":False,"scores_serialized":True,"native_precision":custody.NATIVE_PRECISION,
              "articles":24,"articles_by_width":dict.fromkeys(custody.BANDS,12),"views":list(custody.VIEWS),
              "edits":list(EDITS),"archived_weight_selected_radius":0.05,
              **{field:prepared[field] for field in ("materialization_sha256","source_release_sha256","wire_sha256",
                                                    "ranges_sha256","owner_orientation_sha256","target_packet_sha256")}}
    require(all(receipt.get(key)==val for key,val in expected.items()) and custody.pin(receipt.get("tape_sha256")),
            "safe evaluated worker commitment changed its role, control or protected hash binding")
    counts={"stock_parity_views":6,"issued_weight_views":432,"untouched_views":72,"native_b1_count":582,
            "stock_up_output_and_vocab_exact":True,"frozen_model_and_routed_operands_exact":True}
    require(all(receipt["technical"].get(key)==expected for key,expected in counts.items()),
            "complete evaluation fidelity and score counts required for grade registry")


def collect(stage,journal,prepared,prior,engineering,custody,*,scheduler=None):
    scheduler=engineering.checked if scheduler is None else scheduler
    records=[]
    for seed,route,_ in JOBS:
        identity={"study":JOB_STUDY,"seed":seed,"route":route,"job_name":job_name(prepared,seed,route),
                  "source_release_sha256":prepared["source_release_sha256"]}
        row=json.loads(engineering.plain(journal/f"{seed}-{route}.job.safe.json"),object_pairs_hook=custody.unique)
        require(has_submission(row,identity),"complete exact evaluation submission roster required")
        records.append(row)
    request={row["job_id"]:row for row in records}
    require(len(request)==len(JOBS),"duplicate scheduler identity in the evaluation roster")
    raw=scheduler(["sacct","-nPX","-j",",".join(request),"-o","JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"])
    states={}
    for line in raw.splitlines():
        number,state,exit_code,account,partition,resources=line.split("|")
        require(number in request and number not in states and account==request[number]["account"]
                and partition=="hpg-rtx6000","scheduler lists a foreign evaluation allocation")
        status=state.split()[0].rstrip("+")
        states[number]=status
        if status=="COMPLETED":
            require(exit_code=="0:0" and "gres/gpu=1" in resources.split(","),
                    "one completed evaluation worker has wrong allocation or return code")
        else:
            require(status in engineering.ACTIVE,f"evaluation worker {number} reached terminal state {status}")
    if not all(states.get(number)=="COMPLETED" for number in request):
        return {"study":JOB_STUDY,"complete":False,"jobs":[{"job_id":number,"state":states.get(number,"AWAITING_ACCOUNTING")} for number in request]}
    jobs=[]
    for row in records:
        directory=stage/"results"/f"evaluation-{row['seed']}-{row['route']}-{row['job_id']}"
        custody.private_directory(directory)
        require({file.name for file in directory.iterdir()}=={"execution.safe.json","scores.private.json"},
                "evaluation worker did not produce both exact protected outputs")
        receipt_path=directory/"execution.safe.json"
        receipt_pin=engineering.digest(receipt_path)
        receipt=custody.read_json(receipt_path,receipt_pin,limit=131072)
        admit_safe(receipt,row,prepared,prior,engineering,custody)
        stdout=stage/"logs"/f"{row['job_name']}-{row['job_id']}.out"
        require(engineering.plain(stdout).decode("utf-8").splitlines()[-1]==f"{receipt_pin} execution.safe.json",
                "successful blinded evaluation stdout did not commit the observed receipt")
        tape_pin=sealed_tape_sha256(directory/"scores.private.json")
        require(tape_pin==receipt["tape_sha256"],"private score tape bytes differ from the safe worker commitment")
        jobs.append({key:row[key] for key in ("seed","route","job_id","account")} |
                    {"execution_sha256":receipt_pin,"tape_sha256":tape_pin})
    require(len({row["execution_sha256"] for row in jobs})==6 and len({row["tape_sha256"] for row in jobs})==6,
            "duplicate receipt or private commitment in the exact six-job roster")
    registry={"study":GRADE_JOBS,"score_stage_sha256":engineering.SCORE,
              "materialization_sha256":prepared["materialization_sha256"],
              "source_release_sha256":prepared["source_release_sha256"],
              "target_packet_sha256":prepared["target_packet_sha256"],"jobs":jobs}
    safe_pin=engineering.write_stable(journal/"evaluation-jobs.safe.json",registry,custody)
    return {"study":JOB_STUDY,"complete":True,"evaluation_jobs_sha256":safe_pin,"registry":registry}


def main():
    parser=ArgumentParser(__doc__)
    parser.add_argument("phase",choices=("prepare","dispatch","collect"))
    parser.add_argument("--materialization-job",required=True)
    parser.add_argument("--materialization-sha256",required=True)
    parser.add_argument("--release-sha256")
    args=parser.parse_args()
    os.umask(0o077)
    try:
        require(JOB.fullmatch(args.materialization_job) and PIN.fullmatch(args.materialization_sha256)
                and ((args.phase=="prepare" and args.release_sha256 is None)
                     or (args.release_sha256 is not None and PIN.fullmatch(args.release_sha256))),
                "explicit materialization hash and exact subsequent release pin required")
        user=os.environ["USER"]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+",user),"invalid owner account")
        base=Path("/blue/uf-dsi")/user
        engineering=load_engineering(base)
        stage=base/engineering.SCORER_ROOT
        for path in (stage,stage/"logs",stage/"results"):
            engineering.mode(path,0o700,directory=True)
        custody=engineering.import_custody(stage)
        registry,prior=load_registry(stage,engineering,custody)
        result,material,fields,authority=admit_inputs(base,args.materialization_job,args.materialization_sha256,
                                                      engineering,custody,registry)
        with journal_lock(stage/"logs",args.materialization_job,engineering) as journal:
            if args.phase=="prepare":
                output=prepare(stage,journal,args.materialization_job,result,material,fields,authority,engineering,custody)
            else:
                authority_pin=engineering.write_stable(journal/"projection.safe.json",authority,custody)
                prepared=replay(stage,journal,args.materialization_job,fields,authority_pin,args.release_sha256,material,
                                engineering,custody)
                if args.phase=="dispatch":
                    submitted=[submit_slot(stage,journal,prepared,seed,route,preferred,user,engineering,custody)
                               for seed,route,preferred in JOBS]
                    require(len({row["job_id"] for row in submitted})==6,"six unique evaluation submissions required")
                    output={"study":JOB_STUDY,"jobs":submitted}
                else:
                    output=collect(stage,journal,prepared,prior,engineering,custody)
        print(custody.encode(output).decode("ascii"))
    except (OSError,ValueError,TypeError,KeyError,IndexError,subprocess.CalledProcessError) as error:
        label=str(error) if type(error) is ValueError and re.fullmatch(r"[A-Za-z0-9 ;._-]+",str(error)) else type(error).__name__
        raise SystemExit(f"NQ evaluation coordination stopped ({label}).") from None


if __name__=="__main__":
    main()

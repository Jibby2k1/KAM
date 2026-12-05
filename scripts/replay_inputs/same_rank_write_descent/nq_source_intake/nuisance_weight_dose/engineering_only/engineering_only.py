"""Owner-local coordinator for the eight-case NQ engineering role."""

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


SCORE = "8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118"
WRAPPER = "755cc6c0e2d0c03afc019f7c222dd6287df4f21019fb1321d6aaad7915dbd1a0"
SOURCE_ROLE = "79c222c998f0485bfee03d6535fbe46fae7ccfcce5c33c360ec0204b9319c3ae"
ORIGIN_ROOT = "kam_nq_nuisance_engineering_materialization_v1"
SCORER_ROOT = "kam_nq_nuisance_weight_dose_native_v1"
ORIGIN_PINS = {
    "protocol_sha256": "6721818bd75cbc64815aadf7ebbe755a06196aff89007d862abdc040d9abd2a2",
    "registration_sha256": "532c0630026ee1ce49c5c8d554539c84a25fe3e3a3b58c470e916f46a69a8881",
    "source_seal_sha256": "580052ada34bfdd38e049c89285f0b5e8304d9b987812ecf34968537298c21e8",
    "source_roster_sha256": "d8788b6c176f225842cb7f0ff43a527af1a78bc8ce28d510ffd944a3c159717d",
    "source_implementation_sha256": "c261991bb7393eb0d5c7f20be04b1905dd9c1f8c294932590f66f15476a1ff86",
    "membership_sha256": "a907349f67f88a45c9bd8574f41c13bd0350b20e9bb268d15f7e36187f31b4ac",
}
MATERIAL_MANIFEST = "96bb23d898dcb77d9e83cd5cc24d21e91e3bcc62a68456ac37181a540bf7bc42"
MATERIAL_WRAPPER = "8446914083dd5098defac43de12be6ab2997093b7b6a8357585c62219dbbef09"
PHYSICS_CASE = "kam_nq_evidence_specific_weight_dose_v1/results/physics-54273233"
JOBS = ((731201,"top4-odd","joel.harley"),(731201,"top4-silu","uf-dsi"),
        (731211,"top4-odd","uf-dsi"),(731211,"top4-silu","joel.harley"),
        (731221,"top4-odd","joel.harley"),(731221,"top4-silu","uf-dsi"))
ACCOUNTS = ("joel.harley","uf-dsi")
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB_STUDY, PREPARED = "kam-nq-weight-dose-engineering-submission-v1", "kam-nq-weight-dose-engineering-prepared-v1"
WORKER_FILES = {"materialization.safe.json","source-release.safe.json","tokens.private.json","ranges.private.json","targets.private.json"}
ACTIVE = {"PENDING","RUNNING","CONFIGURING","COMPLETING","SUSPENDED","RESIZING","STAGE_OUT","REQUEUED","REQUEUE_FED","REQUEUE_HOLD"}


def require(check, label):
    if not check:
        raise ValueError(label)


def mode(path, expected, directory=False):
    info = path.stat(follow_symlinks=False)
    good_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    require(good_type and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == expected,
            "protected coordinator mode did not match")


def plain(path, max_size=131072):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor,"rb") as stream:
        metadata = os.fstat(stream.fileno())
        require(stat.S_ISREG(metadata.st_mode) and metadata.st_uid == os.geteuid()
                and stat.S_IMODE(metadata.st_mode) == 0o600 and metadata.st_nlink == 1
                and 0 < metadata.st_size <= max_size, "could not authenticate a protected named file")
        raw = stream.read(max_size+1)
    require(len(raw) == metadata.st_size,"a protected input moved during authentication")
    return raw


def digest(path):
    return sha256(plain(path)).hexdigest()


def verified(path, expected):
    require(PIN.fullmatch(expected) and digest(path) == expected,"published coordinator or ancestor source unexpectedly changed")


def import_custody(stage):
    for name,pin in (("SCORE.sha256",SCORE),("weight_dose_native.sbatch",WRAPPER),("scoring_role.py",SOURCE_ROLE)):
        verified(stage/name,pin)
    source_names = {"scoring_role.py","score_weight_dose.py","fixture_weight_dose_score.py","EVALUATION_PROSPECT.md"}
    entries = [line.split("  ") for line in plain(stage/"SCORE.sha256").decode("ascii").splitlines()]
    names = {name: pin for pin,name in entries}
    require(len(entries) == len(names) and set(names) == source_names,"wrong exact score code manifest members")
    for name,pin in names.items():
        verified(stage/name,pin)
    module_spec = importlib.util.spec_from_file_location("_nq_engineering_custody",stage/"scoring_role.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def checked(command, **kwargs):
    result = subprocess.run(command, text=True, capture_output=True, **kwargs)
    require(result.returncode == 0, "scheduler or protected coordinator command did not complete")
    return result.stdout


def cpu_completed(job, scheduler=checked):
    result = scheduler(["sacct","-nPX","-j",job,"-o","JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"])
    rows = [line.split("|") for line in result.splitlines()]
    require(len(rows)==1 and rows[0][:5] == [job,"COMPLETED","0:0","uf-dsi","hpg-default"]
            and not any("gres/gpu" in part for part in rows[0][5].split(",")),
            "registered engineering materialization requires successful UF-DSI CPU lineage")


def source_scope(base, job):
    origin = base/ORIGIN_ROOT
    result = origin/"results"/f"engineering-{job}"
    require(result.resolve() == result,"materialization source must be the literal published engineering location")
    return origin,result


def admit_inputs(base, job, material_pin, custody):
    cpu_completed(job)
    origin,result = source_scope(base,job)
    for directory in (origin,origin/"source",origin/"results",origin/"logs",result):
        custody.private_directory(directory)
    verified(origin/"source/ISSUE.sha256",MATERIAL_MANIFEST)
    verified(origin/"source/nuisance_engineering_materialize.sbatch",MATERIAL_WRAPPER)
    verified(origin/"source/PROSPECT.md",ORIGIN_PINS["protocol_sha256"])
    require(f"{material_pin} materialization.safe.json" in plain(origin/"logs"/f"{job}.out").decode("utf-8").splitlines(),
            "materialization safe pin lacks exact scheduler-stdout commitment")
    material_path = result/"materialization.safe.json"
    material = custody.read_json(material_path,material_pin,limit=131072)
    require(all(material.get(key) == expected for key,expected in ORIGIN_PINS.items()),
            "registered source replay, roster, registration or membership digest changed")
    pins = custody.admit_materialization(material,"engineering")
    physics = custody.read_json(base/PHYSICS_CASE/"execution.safe.json",custody.PHYSICS)
    fields = {"role":"engineering", "protocol_sha256":custody.PROTOCOL, "physics_sha256":custody.PHYSICS,
              "materialization_sha256":material_pin,"wire_sha256":pins[custody.FILES[0]],
              "ranges_sha256":pins[custody.FILES[1]],"owner_orientation_sha256":pins[custody.FILES[2]],
              "engineering_registry":None}
    authority = fields | {"study":custody.PROJECTION,"worker_stage_sha256":SCORE,"owner_target_projection_authorized":True}
    require(custody.admit_projection(authority,"engineering",material,material_pin,physics,None) == pins,
            "exact common physics and engineering projection registration are required")
    return result,material,fields,authority


def save_raw(path, raw):
    fd = os.open(path,os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def write_stable(path, value, custody):
    if os.path.lexists(path):
        existing = plain(path)
        require(existing == custody.encode(value)+b"\n","an existing transaction object disagrees with current authorization")
        return sha256(existing).hexdigest()
    commitment = custody.write_once(path,value)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return commitment


@contextmanager
def journal_lock(logs, material_job):
    parent = logs/f"engineering-control-{material_job}"
    parent.mkdir(mode=0o700,exist_ok=True)
    mode(parent,0o700,directory=True)
    fd = os.open(parent/".coordination.lock",os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW,0o600)
    try:
        mode(parent/".coordination.lock",0o600)
        fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield parent
    finally:
        os.close(fd)


def prepared_summary(fields, job, projection_pin, target_pin, release_pin):
    return {"study":PREPARED,"materialization_job_id":job,"score_stage_sha256":SCORE,
            "native_wrapper_sha256":WRAPPER,"projection_authority_sha256":projection_pin,
            "materialization_sha256":fields["materialization_sha256"],"source_release_sha256":release_pin,
            "target_packet_sha256":target_pin,"wire_sha256":fields["wire_sha256"],
            "ranges_sha256":fields["ranges_sha256"],"owner_orientation_sha256":fields["owner_orientation_sha256"],
            "physics_receipt_sha256":fields["physics_sha256"],"allowed_role":"engineering",
            "articles":8,"evaluation_opened":False,"score_rows_emitted":False}


def prepare(stage, journal, job, material_pin, result, material, fields, authority, custody):
    projection_pin = write_stable(journal/"projection.safe.json",authority,custody)
    worker = stage/"engineering-worker"
    committed = journal/"prepared.safe.json"
    if os.path.lexists(committed):
        old = json.loads(plain(committed),object_pairs_hook=custody.unique)
        return replay_prepared(stage,journal,job,fields,projection_pin,old["source_release_sha256"],material,custody)
    for directory in (result/"worker",result/"owner"):
        custody.private_directory(directory)
    wire_src, range_src, owner_src = (result/path for path in custody.FILES)
    wire_raw = custody.read_sealed(wire_src,fields["wire_sha256"])
    range_raw = custody.read_sealed(range_src,fields["ranges_sha256"])
    orientation = custody.read_json(owner_src,fields["owner_orientation_sha256"])
    wire,ranges = (json.loads(raw,object_pairs_hook=custody.unique) for raw in (wire_raw,range_raw))
    packet = custody.prepare_packet(material,material_pin,wire,ranges,orientation)
    target_pin = custody.file_digest(packet)
    release = fields | {"study":custody.RELEASE,"target_packet_sha256":target_pin,"scoring_authorized":True}
    custody.admit_release(release,"engineering",material,material_pin)
    release_pin = custody.file_digest(release)
    if not os.path.lexists(worker):
        with TemporaryDirectory(prefix=".eng-blind-stage-",dir=journal) as scratch:
            pending = Path(scratch)/"engineering-worker"
            pending.mkdir(mode=0o700)
            for name,raw in (("tokens.private.json",wire_raw),("ranges.private.json",range_raw),
                             ("materialization.safe.json",custody.read_sealed(result/"materialization.safe.json",material_pin))):
                save_raw(pending/name,raw)
            require(custody.write_once(pending/"targets.private.json",packet) == target_pin
                    and custody.write_once(pending/"source-release.safe.json",release) == release_pin,
                    "staged worker bytes disagree with the independent narrow role preparation")
            require(not os.path.lexists(worker),"protected worker scope unexpectedly exists")
            os.rename(pending,worker)
    summary = prepared_summary(fields,job,projection_pin,target_pin,release_pin)
    authenticate_stage(worker,fields,release_pin,material,custody)
    write_stable(committed,summary,custody)
    return summary


def authenticate_stage(worker, fields, release_pin, material, custody):
    mode(worker,0o700,directory=True)
    require({path.name for path in worker.iterdir()} == WORKER_FILES,"engineering must stage exactly five worker files")
    for filename in WORKER_FILES:
        mode(worker/filename,0o600)
    release = custody.read_json(worker/"source-release.safe.json",release_pin,limit=131072)
    custody.admit_release(release,"engineering",material,fields["materialization_sha256"])
    require(all(release[key] == expected for key,expected in fields.items()),"staged role release has different source authority")
    for name,key in (("materialization.safe.json","materialization_sha256"),("tokens.private.json","wire_sha256"),
                     ("ranges.private.json","ranges_sha256"),("targets.private.json","target_packet_sha256")):
        custody.read_sealed(worker/name,release[key])
    return release


def replay_prepared(stage,journal,job,fields,projection_pin,release_pin,material,custody):
    released = authenticate_stage(stage/"engineering-worker",fields,release_pin,material,custody)
    frozen = prepared_summary(fields,job,projection_pin,released["target_packet_sha256"],release_pin)
    require(plain(journal/"prepared.safe.json") == custody.encode(frozen)+b"\n","prepared release seal differs from restart arguments")
    return frozen


def job_name(prepared, seed, route):
    return f"kam-nqwe-{prepared['source_release_sha256'][:20]}-{seed}-{route.removeprefix('top4-')}"


def live_jobs(name,start,operator,scheduler=checked):
    accounting = scheduler(["sacct","-nPX","--user",operator,"--name",name,"--starttime",start,
                            "-o","JobIDRaw,JobName,Account,Partition"])
    queue = scheduler(["squeue","--noheader","--user",operator,"--name",name,"--format=%i|%j|%a|%P"])
    result = {}
    for line in (accounting+("\n" if accounting and queue else "")+queue).splitlines():
        if not line:
            continue
        number,found,account,partition = line.split("|")
        require(JOB.fullmatch(number) and found == name and account in ACCOUNTS and partition == "hpg-rtx6000",
                "unexpected scheduler identity occupied a deterministic engineering slot")
        require(number not in result or result[number] == account,"scheduler account differs between views")
        result[number] = account
    return result


def numbered_output(raw):
    match = re.fullmatch(r"([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?",raw.strip(),re.ASCII)
    require(match is not None,"unknown sbatch receipt; the durable intent must be reconciled rather than retried")
    return match.group(1)


def command(stage, prepared, seed, route, name, account):
    return ["sbatch","--parsable","--partition=hpg-rtx6000",f"--account={account}",f"--qos={account}",
            "--gres=gpu:1","--cpus-per-task=4","--mem=40G","--time=00:30:00",f"--job-name={name}",
            f"--output=logs/{name}-%j.out",f"--error=logs/{name}-%j.err",
            "weight_dose_native.sbatch","engineering",str(seed),route,SCORE,WRAPPER,
            prepared["materialization_sha256"],prepared["source_release_sha256"]]


def submit_slot(stage, journal, prepared, seed, route, preferred, user, custody, scheduler=checked, discover=live_jobs,
                clock=lambda: datetime.now(timezone.utc)):
    name = job_name(prepared,seed,route)
    identity = {"study":JOB_STUDY,"seed":seed,"route":route,"job_name":name,
                "source_release_sha256":prepared["source_release_sha256"]}
    intent = journal/f"{seed}-{route}.intent.safe.json"
    receipt = journal/f"{seed}-{route}.job.safe.json"
    if os.path.lexists(receipt):
        registered = json.loads(plain(receipt),object_pairs_hook=custody.unique)
        require(set(registered)==set(identity)|{"job_id","account"} and all(registered[k]==value for k,value in identity.items())
                and JOB.fullmatch(registered["job_id"]) and registered["account"] in ACCOUNTS,
                "previous successful engineering launch receipt is invalid")
        return registered
    if not os.path.lexists(intent):
        start = (clock()-timedelta(days=2)).strftime("%Y-%m-%d")
        require(not discover(name,start,user),"scheduler already has an unbound engineering job with the exact registered name")
        choices = (preferred, next(account for account in ACCOUNTS if account!=preferred))
        account = None
        for candidate in choices:
            cmd = command(stage,prepared,seed,route,name,candidate)
            try:
                scheduler([cmd[0],"--test-only",*cmd[1:]],cwd=stage)
            except ValueError:
                continue
            account = candidate
            break
        require(account is not None,"neither permitted non-Bala account passed scheduler preflight")
        intent_value = identity | {"account":account,"account_search_start":start}
        write_stable(intent,intent_value,custody)
        raw = scheduler(command(stage,prepared,seed,route,name,account),cwd=stage)
        number = numbered_output(raw)
    else:
        recorded = json.loads(plain(intent),object_pairs_hook=custody.unique)
        require(set(recorded)==set(identity)|{"account","account_search_start"}
                and all(recorded[key]==val for key,val in identity.items())
                and recorded["account"] in ACCOUNTS and re.fullmatch(r"\d{4}-\d{2}-\d{2}", recorded["account_search_start"]),
                "existing durable scheduler intent does not belong to this exact role")
        account = recorded["account"]
        possible = discover(name,recorded["account_search_start"],user)
        require(len(possible)==1 and set(possible.values())=={account},
                "ambiguous submit intent remains sealed; do not issue a duplicate")
        number, = possible
    sealed = identity | {"job_id":number,"account":account}
    write_stable(receipt,sealed,custody)
    return sealed


def collect(stage, journal, prepared, custody, scheduler=checked):
    records = [json.loads(plain(journal/f"{seed}-{route}.job.safe.json"),object_pairs_hook=custody.unique)
               for seed,route,_ in JOBS]
    ids = set()
    for row, (seed,route,_) in zip(records,JOBS,strict=True):
        number = row["job_id"]
        require(custody.exact(row,{"study","seed","route","job_name","job_id","account","source_release_sha256"})
                and (row["seed"],row["route"])==(seed,route) and row["job_name"]==job_name(prepared,seed,route)
                and row["study"]==JOB_STUDY and row["account"] in ACCOUNTS
                and JOB.fullmatch(number) and number not in ids and row["source_release_sha256"]==prepared["source_release_sha256"],
                "the recorded six submitted slots are incomplete or repeated")
        ids.add(number)
    request = {row["job_id"]:row for row in records}
    raw = scheduler(["sacct","-nPX","-j",",".join(request),"-o","JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"])
    states = {}
    for line in raw.splitlines():
        number,state,exit_code,account,partition,resource = line.split("|")
        require(number in request and number not in states and account == request[number]["account"]
                and partition=="hpg-rtx6000","scheduler status does not bind the exact admitted engineering allocation")
        status = state.split()[0].rstrip("+")
        states[number] = status
        if status=="COMPLETED":
            require(exit_code=="0:0" and "gres/gpu=1" in resource.split(","),"one completed job has wrong allocation or return code")
        else:
            require(status in ACTIVE,f"engineering worker {number} reached terminal state {status}")
    if not all(states.get(number)=="COMPLETED" for number in request):
        return {"study":JOB_STUDY,"complete":False,"jobs":[{"job_id":number,"state":states.get(number,"AWAITING_ACCOUNTING")} for number in request]}
    registry = {"engineering_materialization_sha256":prepared["materialization_sha256"],
                "engineering_target_packet_sha256":prepared["target_packet_sha256"],
                "engineering_source_release_sha256":prepared["source_release_sha256"],"jobs":[]}
    for row in records:
        path = stage/"results"/f"engineering-{row['seed']}-{row['route']}-{row['job_id']}"
        receipt_pin = digest(path/"execution.safe.json")
        stdout = stage/"logs"/f"{row['job_name']}-{row['job_id']}.out"
        require(plain(stdout).decode("utf-8").splitlines()[-1] == f"{receipt_pin} execution.safe.json",
                "an exact technical receipt was not committed in matching successful stdout")
        registry["jobs"].append({key:row[key] for key in ("seed","route","job_id","account")} | {"execution_sha256":receipt_pin})
    pins = custody.admit_engineering(registry,SCORE,stage/"results")
    require(len(pins)==6,"six independently authenticated no-score receipts are required")
    safe_pin = write_stable(journal/"engineering-registry.safe.json",registry,custody)
    return {"study":JOB_STUDY,"complete":True,"registry_sha256":safe_pin,"registry":registry}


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
                "explicit materialization and phase pin admission required")
        user=os.environ["USER"]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+",user),"invalid owner account")
        base=Path("/blue/uf-dsi")/user
        stage=base/SCORER_ROOT
        for directory in (stage,stage/"logs",stage/"results"):
            mode(directory,0o700,directory=True)
        custody=import_custody(stage)
        result,material,fields,authority=admit_inputs(base,args.materialization_job,args.materialization_sha256,custody)
        with journal_lock(stage/"logs",args.materialization_job) as journal:
            if args.phase=="prepare":
                out=prepare(stage,journal,args.materialization_job,args.materialization_sha256,result,material,fields,authority,custody)
            else:
                projection_pin=write_stable(journal/"projection.safe.json",authority,custody)
                prepared=replay_prepared(stage,journal,args.materialization_job,fields,projection_pin,args.release_sha256,material,custody)
                if args.phase=="dispatch":
                    staged=[submit_slot(stage,journal,prepared,seed,route,preferred,user,custody) for seed,route,preferred in JOBS]
                    require(len({row["job_id"] for row in staged})==6,"released scheduler IDs are not unique")
                    out={"study":JOB_STUDY,"jobs":staged}
                else:
                    out=collect(stage,journal,prepared,custody)
        print(custody.encode(out).decode("ascii"))
    except (OSError,ValueError,TypeError,KeyError,IndexError,subprocess.CalledProcessError) as error:
        label=str(error) if type(error) is ValueError and re.fullmatch(r"[A-Za-z0-9 ;._-]+",str(error)) else type(error).__name__
        raise SystemExit(f"NQ engineering coordination stopped ({label}).") from None


if __name__=="__main__":
    main()

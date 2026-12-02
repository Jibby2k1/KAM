"""Repeat the nine previously admitted replication metadata paths and compare prefixes."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
from pathlib import Path
import secrets
import sys
from time import monotonic, sleep


HERE = Path(__file__).resolve().parent
PARENT = "d1c615fbecdef2c4ea67a87a893942cc32938c7c6a9bec28aca8c30f53a3ba97"
COMMISSIONING_CONFIRMATION = "bb6ac6e21c94adc941331d015dd9e483779482a06eb2adcee34570107356cbbf"
REPLICATION_SOURCE = "aa26cd86787c95f4222d608f0d630827b380c160d76e700b42ce6c00c9347a99"
REPLICATION_PLAN = "704ebbccb0cc878c0285fe4a0a2562d473ad994b377de9df2d1a44390aa719de"
AUTHORIZATION = "owner-authorizes-E388-nine-admitted-PyPI-replication-rereads"
STUDY = "kam-e388-pypi-replication-prefix-confirmation-v1"


def imported(root):
    from hashlib import sha256

    root = root.resolve()
    pin = lambda path: sha256(path.read_bytes()).hexdigest()
    manifest = root/"E383_REPLICATION_STAGE.sha256"
    if pin(manifest) != REPLICATION_SOURCE:
        raise ValueError("bad exact original replication source pin")
    for entry in manifest.read_text().splitlines():
        digest, name = entry.split(maxsplit=1)
        item = root/name
        if item.resolve().parent != root or item.is_symlink() or pin(item) != digest:
            raise ValueError("bad original replication source member")
    sys.path.insert(0, str(root))
    files = ("replicate_e383","confirm_e387","prospect_e383","capture_e383")
    modules = tuple(import_module(name) for name in files)
    if not all(Path(module.__file__).resolve() == root/(name+".py")
               for module,name in zip(modules,files,strict=True)):
        raise ValueError("replication import provenance")
    return modules


def with_status(prospect, states, frame):
    capacity = prospect.capacity(states, "replication", frame)
    return {**capacity,
            "status":"provisional-capacity-pass" if capacity["provisional-pass"] else "capacity-below-floor"}


def baseline(inherited, prefix, p, safe_raw, owner, frame, *, expected=PARENT):
    p.checked(p.sha(safe_raw)==expected,"replication-safe-receipt-digest")
    original=prefix.local_json(safe_raw,"replication-safe-receipt-JSON")
    expected_fields={"study":frame["study"],"phase":"replication-first-metadata","frame_sha256":p.FRAME_PIN,
        "first_safe_sha256":prefix.PARENT_PIN,"e387_confirmed_safe_sha256":COMMISSIONING_CONFIRMATION,
        "replication_protocol_sha256":inherited.REPLICATION_PROTOCOL_PIN,"replication_plan_sha256":REPLICATION_PLAN,
        "planned":10,"attempted":10,"verified_representation_count":9,
        "representation_dispositions":{"body-cap":1,"verified-representation":9},
        "halt":None,"raw_body_retained":False,"per_row_exported":False,"package_payload_accessed":False,
        "replication_confirmation_contacted":False}
    p.checked(all(k in original and original[k]==v for k,v in expected_fields.items()),
              "replication-first-receipt provenance or role changed")
    p.checked(original["capacity"]["provisional-pass"] is True and original["projection_dispositions"]["typed-projects"]==9,
              "first independent cohort did not qualify")
    role=frame["roles"]["replication"]
    roster={m["name"] for m in role["projects"]}
    p.checked(set(owner)=={"nonce_hex","transport","typed"} and prefix.HEXSHA.fullmatch(owner["nonce_hex"]),
              "native first replication custody fields")
    nonce=bytes.fromhex(owner["nonce_hex"])
    wire,typed=owner["transport"],owner["typed"]
    p.checked(len(wire)==len(typed)==9 and set(wire)==set(typed) and set(typed)<=roster,
              "native first replication complete admitted roster")
    p.checked(p.sha(b"E383-replication-wire-v1\0"+nonce+p.canonical(wire))==original["wire_commitment_sha256"]
         and p.sha(b"E383-replication-typed-v1\0"+nonce+p.canonical(typed))==original["projection_commitment_sha256"],
         "native first replication nonce-bound provenance")
    for measurement in wire.values():
        prefix.valid_transport(measurement,frame)
    p.checked(sum(row["body_bytes"] for row in wire.values())==original["verified_representation_body_bytes"]
         and sum(row["header_bytes"] for row in wire.values())==original["verified_initial_header_bytes"],
         "native first replication count ledger")
    rebuilt={name:prefix.rebuild(name,table,frame) for name,table in typed.items()}
    p.checked(p.canonical(with_status(p,{name: item[1] for name,item in rebuilt.items()},frame))
           ==p.canonical(original["capacity"]),"native first replication capacity rerun")
    p.checked(sum(state.status=="exact" for _,states in rebuilt.values() for state in states)
              ==original["projection_dispositions"]["exact"],"native first exact-release census changed")
    return original,rebuilt


def confirm(prefix,p,capture,frame,original,rebuilt,reader,nonce,*,tick=monotonic,wait=sleep):
    p.checked(isinstance(nonce,bytes) and len(nonce)==32,"replication confirmation random commitment nonce")
    role=frame["roles"]["replication"]
    transport=frame["transport"]
    matching={}
    booked={}
    typed={}
    before={name:prefix.cohort_prefix(*v,role,frame) for name,v in rebuilt.items()}
    after={}
    dispositions=Counter()
    deadline=tick()+transport["maximum_round_s"]
    previous=None
    attempts=0
    halt=None
    for member in role["projects"]:
        name=member["name"]
        if name not in rebuilt:
            continue
        if previous is not None:
            delay=min(deadline,previous+transport["minimum_start_gap_s"])-tick()
            if delay>0:
                wait(delay)
        if tick()>=deadline:
            halt="round-deadline"
            break
        previous=tick()
        attempts+=1
        try:
            body,doc,measurement=reader(member["path"],frame,deadline)
            prefix.valid_transport(measurement,frame)
            p.checked(len(body)==measurement["body_bytes"] and p.sha(body)==measurement["body_sha256"],
                      "replication confirmation body binding")
            booked[name]=measurement
            p.checked(sum(m["body_bytes"] for m in booked.values())<=transport["body_bytes_per_round"],"round-body-cap")
            states,_=p.project(body,name,frame)
            typed[name]=capture.private_project(doc,name,states,frame)
            files,observations=prefix.rebuild(name,typed[name],frame)
            after[name]=prefix.cohort_prefix(files,observations,role,frame)
            decision=prefix.compare(before[name],after[name])
            dispositions[decision]+=1
            matching[name]=observations
        except p.SourceStop as failure:
            why=str(failure)
            dispositions[why]+=1
            if why in ("http-rate-limit","round-body-cap"):
                halt=why
                break
    if tick()>=deadline and halt is None:
        halt="round-deadline"
    all_equal=(halt is None and attempts==len(before)==len(after)==len(booked)==9
               and dispositions=={"prefix-equal":9})
    repeated=with_status(p,matching,frame)
    no_capacity_change=len(matching)==9 and p.canonical(repeated)==p.canonical(original["capacity"])
    result={"study":STUDY,"original_replication_safe_sha256":PARENT,"frame_sha256":p.FRAME_PIN,
            "attempted":attempts,"original_admitted":len(before),"verified":len(booked),
            "equal_prefix_projects":dispositions["prefix-equal"],"verified_bytes":sum(
                m["body_bytes"] for m in booked.values()),"halt":halt,"dispositions":dict(dispositions),
            "all_cutoff_capacity_gates_reproduce":no_capacity_change,
            "capacity":original["capacity"] if all_equal and no_capacity_change else None,
            "decision":"confirmed" if all_equal and no_capacity_change else "confirmation-stopped",
            "before_prefix_commitment_sha256":p.sha(b"E388-before-v1\0"+nonce+p.canonical(before)),
            "after_prefix_commitment_sha256":p.sha(b"E388-after-v1\0"+nonce+p.canonical(after)),
            "wire_commitment_sha256":p.sha(b"E388-wire-v1\0"+nonce+p.canonical(booked)),
            "typed_commitment_sha256":p.sha(b"E388-typed-v1\0"+nonce+p.canonical(typed)),
            "raw_bodies_or_artifacts_retained":False,"per_row_exported":False}
    private={"nonce_hex":nonce.hex(),"before":before,"after":after,"transport":booked,"typed":typed}
    return result,private


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--original-private",type=Path,required=True)
    parser.add_argument("--destination",type=Path,required=True)
    parser.add_argument("--authorize",required=True)
    args=parser.parse_args()
    inherited,prefix,p,capture=imported(args.source)
    p.checked(args.authorize==AUTHORIZATION,"explicit E388 scope guard")
    path=args.destination
    p.checked(path.is_absolute() and path.parent.resolve()==path.parent and not path.exists()
              and not path.is_symlink(),"fresh E388 owner output")
    frame=p.load_frame()
    original, rebuilt=baseline(inherited,prefix,p,(HERE/"REPLICATION_PARENT.safe.json").read_bytes(),
                              prefix.read_parent_private(args.original_private),frame)
    started=inherited.clock_utc()
    p.checked(p.utc_us(started)>=p.utc_us(original["capture_ended_utc"]),"E388 precedes parent replication")
    path.mkdir(mode=0o700)
    safe, private=confirm(prefix,p,capture,frame,original,rebuilt,inherited.live_reader,secrets.token_bytes(32))
    safe.update(capture_started_utc=started,capture_ended_utc=inherited.clock_utc())
    capture.write_fresh(path/"confirmation.private.json",private)
    capture.write_fresh(path/"confirmation.safe.json",safe)
    print("E388 read-only replication confirmation finished in owner custody")


if __name__=="__main__":
    main()

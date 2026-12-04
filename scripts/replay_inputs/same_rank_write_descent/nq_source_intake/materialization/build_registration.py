"""Verify completed source-only intake and bind the exact selective issuance."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from subprocess import check_output

import materialize_learning_roles as issue
from verify_predecessor import stable_file


SOURCE_JOB = "54257032"
PROTOCOL_PIN = "7d12413ee2c46fcb9acf0a11b936b2084a5ae6fbdcf26f90e6a85d525161b10a"
PREDECESSOR_SAFE = "d3ef911f01228be64ce0c41b5dd554aef7b00e7f7730c673fbc3ab7c1fad83c0"
PREDECESSOR_PRIVATE = "c41e098be7dd98b47e9459e840914adad74d12bf37b98444024d8090c684434a"
require, digest = issue.require, issue.digest


def registration_value(safe, source_sha):
    memberships = safe["membership_sha256_by_role"]
    fixed = {"study":issue.intake.STUDY,"protocol_sha256":issue.intake.PROTOCOL,
             "implementation_sha256":issue.INTAKE_PIN,"publisher_registry_sha256":issue.prefix.AUTHORITY,
             "prefix27_reservation_sha256":PREDECESSOR_SAFE,"prefix27_membership_sha256":PREDECESSOR_PRIVATE,
             "prefix27_role_pointers_resolved":96,"original_role_pointers_resolved":112,
             "prefix":45,"new_member_first_rank":28,"new_member_last_rank":45,
             "all_45_graph_rows_projected_before_geometry":True,"predecessor_graph_exact":True,
             "predecessor_held_membership_changed":False,
             "source_capacity_passed":True,"membership_issued":True,
             "sealed_by_role_and_width":issue.ROLE_COUNTS,**issue.intake.FLAGS}
    require(issue.pin(source_sha) and digest(safe) == source_sha
            and issue.exact_replay({name:safe.get(name) for name in fixed},fixed)
            and issue.pin(safe["expanded_source_roster_sha256"]) and set(memberships) == set(issue.ROLE_COUNTS)
            and all(issue.pin(pin) for pin in memberships.values()) and len(set(memberships.values())) == 3,
            "verified source intake did not release three distinct complete learning roles")
    return {"study":issue.REGISTRATION,"protocol_sha256":PROTOCOL_PIN,"source_seal_sha256":source_sha,
            "source_roster_sha256":safe["expanded_source_roster_sha256"],
            "intake_implementation_sha256":issue.INTAKE_PIN,"membership_sha256_by_role":memberships,
            "role_counts_by_width":issue.ROLE_COUNTS,"authorize_training_labels_for":["basis","optimizer"],
            "development_orientation_owner_only":True,"model_execution_authorized":False,"scoring_authorized":False}


def authenticate_source(root, owner, expected):
    fields = check_output(["sacct","--allocations","--jobs",SOURCE_JOB,"--noheader","--parsable2",
                           "--format","JobIDRaw,State,ExitCode,User,Account,Partition,ReqTRES"],text=True).splitlines()
    require(len(fields) == 1,"source allocation could not be attributed")
    allocation = fields[0].split("|")
    require(allocation[:6] == [SOURCE_JOB,"COMPLETED","0:0",owner,"uf-dsi","hpg-default"]
            and len(allocation) == 7 and "gpu" not in allocation[6],
            "exact source CPU allocation is not complete")
    bundle = root/"results"/f"intake-{SOURCE_JOB}"
    issue.census.owner_directory(bundle)
    safe_pin,safe_bytes = stable_file(bundle/"source-intake.safe.json",private=True,size_limit=1<<20,keep=True)
    _,log = stable_file(root/"logs"/f"{SOURCE_JOB}.out",private=False,size_limit=1<<20,keep=True)
    lines = [line for line in log.splitlines() if line.endswith(b" source-intake.safe.json")]
    require(safe_pin == expected and lines == [(safe_pin+" source-intake.safe.json").encode("ascii")],
            "independently supplied source digest does not match the completed CPU job release")
    safe = json.loads(safe_bytes)
    registration = registration_value(safe,safe_pin)
    for role,pin in registration["membership_sha256_by_role"].items():
        actual,_ = stable_file(bundle/f"{role}.private.json",private=True,size_limit=1<<20,keep=False)
        require(pin == actual,"a protected learning pointer file differs from its committed digest")
    return registration


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",required=True,type=Path)
    parser.add_argument("--source-seal-sha256",required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out",type=Path)
    action.add_argument("--verify-registration",nargs=2,metavar=("REGISTRATION","SHA256"))
    args = parser.parse_args()
    issue.census.pinned_bytes(args.protocol,PROTOCOL_PIN,check_only=True)
    owner = os.environ["USER"]
    root = Path("/blue/uf-dsi")/owner/"kam_nq_write_learning_intake_cpu_v1"
    try:
        value = authenticate_source(root,owner,args.source_seal_sha256)
        if args.out is not None:
            issue.census.owner_directory(args.out.parent)
            result = issue.census.write_private(args.out,value)
        else:
            path,result = args.verify_registration
            archived = issue.custody.sealed_json(Path(path),result)
            require(issue.exact_replay(archived,value),"independent materialization registration did not replay")
    except (OSError,ValueError,TypeError,KeyError,IndexError) as error:
        raise SystemExit(f"Materialization registration stopped ({type(error).__name__}).") from None
    print(result)


if __name__ == "__main__":
    main()

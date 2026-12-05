"""Bind a separate authorization record from the exact safe source-only release."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from subprocess import check_output

import materialize_nuisance_role as n
from verify_predecessor import stable_file


JOB = "54272101"
ROLE_ROOT = "kam_nq_nuisance_source_replay_v1"


def prepare(base, *, role, expected_source, protocol_sha):
    root=base/ROLE_ROOT
    stage=root/"source"
    output=root/"results"/f"replay-{JOB}"
    accounting=check_output(["sacct","-X","-n","-P","-j",JOB,"-o",
                             "JobIDRaw,State,ExitCode,User,Account,Partition,WorkDir,AllocTRES"],text=True).splitlines()
    n.require(len(accounting)==1,"not one exact source job allocation")
    row=accounting[0].split("|")
    n.require(len(row)==8 and row[:7]==[JOB,"COMPLETED","0:0",base.name,"uf-dsi","hpg-default",str(stage)]
              and "gpu" not in row[7],"separate materialization needs the completed approved source CPU job")
    actual,safe_raw=stable_file(output/"fresh-source.safe.json",private=True,size_limit=1<<20,keep=True)
    _,stdout=stable_file(root/"logs"/f"{JOB}.out",private=False,size_limit=1<<20,keep=True)
    n.require(actual==expected_source and [line for line in stdout.splitlines() if line.endswith(b" fresh-source.safe.json")]
              ==[f"{actual} fresh-source.safe.json".encode()],"source release differs from its authenticated stdout commitment")
    safe=json.loads(safe_raw)
    expected={"study":n.intake.STUDY,"protocol_sha256":n.intake.PROTOCOL,"implementation_sha256":n.SOURCE_CODE,
              "publisher_registry_sha256":n.prefix.AUTHORITY,"prefix45_source_roster_sha256":n.intake.CURRENT_SOURCE_ROSTER,
              "prefix45_intake_sha256":n.intake.SOURCE45,"eligible_unused_components_by_width":n.intake.REMAINDER,
              "protected_explicit_components":272,"prefix27_confirmation_components_protected":96,
              "exact_unused_capacity_replayed":True,"membership_issued":True,"sealed_counts_by_role_and_width":n.ROLE_COUNTS,
              **n.intake.intake.FLAGS,**n.CLOSURE}
    n.require(n.digest(safe)==actual and n.previous.exact_replay({field:safe.get(field) for field in expected},expected)
              and set(safe["memberships_sha256"])==set(n.ROLE_COUNTS),
              "verified source-only replay did not authorize the exact nominated new role")
    registration=n.registration_for(safe,role,protocol_sha256=protocol_sha,safe_sha256=actual)
    pointer_digest,_=stable_file(output/f"{role}.private.json",private=True,size_limit=1<<20,keep=False)
    n.require(pointer_digest==registration["membership_sha256"],"protected pointer bytes changed for the selected role")
    return registration


def main():
    os.umask(0o077)
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=tuple(n.ROLE_COUNTS),required=True)
    cli.add_argument("--protocol",type=Path,required=True)
    cli.add_argument("--protocol-sha256",required=True)
    cli.add_argument("--source-seal-sha256",required=True)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path)
    mode.add_argument("--verify-registration",nargs=2,metavar=("REGISTRATION","SHA"))
    args=cli.parse_args()
    n.census.pinned_bytes(args.protocol,args.protocol_sha256,check_only=True)
    base=Path("/blue/uf-dsi")/os.environ["USER"]
    try:
        record=prepare(base,role=args.role,expected_source=args.source_seal_sha256,protocol_sha=args.protocol_sha256)
        if args.out is None:
            path,result=args.verify_registration
            sealed=n.previous.custody.sealed_json(Path(path),result)
            n.require(n.previous.exact_replay(sealed,record),"published role registration does not replay")
        else:
            n.census.owner_directory(args.out.parent)
            result=n.census.write_private(args.out,record)
    except (OSError,TypeError,ValueError,KeyError,IndexError) as error:
        raise SystemExit(f"Source-only nuisance registration stopped ({type(error).__name__}).") from None
    print(result)


if __name__=="__main__":
    main()

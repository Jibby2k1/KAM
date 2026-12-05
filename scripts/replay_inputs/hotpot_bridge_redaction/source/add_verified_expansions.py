"""Replace five conservative base-role projections with their verified expansions."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

EXPECTED={"conditioned_union_v1","multi_anchor_expansion_v1","broad_anchor_v1",
          "dense_hybrid_anchor_v1","expansion_guard_v1"}
BASE_RECEIPT="7b2e3754d69cb5719ee75bfb36e6e240de7710b74c119479a3334b1d37a5d516"
INVENTORY="970a06a994c03a65d119e57168ae3b611f385b97f3aded0e31615a3289da1405"
PRIOR="2468ef4fe9275b26a7d6dc57d85ffca2fe5d74270ff20e2dbf559f486c6d6989"


def checked(ok):
    if not ok:
        raise ValueError("The supplemental archive or original preflight authority changed")


def main():
    base=Path("/blue/uf-dsi")/os.environ["USER"]
    stage=Path(os.environ["SLURM_SUBMIT_DIR"])
    checked(stage==Path.cwd() and stage.name.startswith("kam_hotpot_bridge_source_preflight_v1."))
    previous=base/"kam_hotpot_bridge_source_preflight_v1.eculj08w"
    archive=base/"kam_hotpot_published_added_history_v1.8nMf2i7r"
    status=subprocess.check_output(["sacct","-j","54297750","-nPX","-o","JobID,Account,Partition,State,ExitCode"],
                                   text=True).strip()
    checked(status=="54297750|uf-dsi|hpg-default|COMPLETED|0:0")
    result=archive/"results/projection-54297750"
    raw=(result/"added-projections.safe.json").read_bytes()
    checked((archive/"logs/54297750.out").read_text().strip()==sha256(raw).hexdigest())
    added=json.loads(raw)
    checked(added["study"]=="kam-hotpot-archived-added-pool-projection-v1" and
            added["inventory_sha256"]==INVENTORY and added["base_projection_sha256"]==BASE_RECEIPT and
            added["model_scoring_authorized"] is False and set(added["merged_projections"])==EXPECTED)
    old=(previous/"authority/history.json").read_bytes()
    checked(sha256(old).hexdigest()==PRIOR)
    ledger=json.loads(old)
    for role,entry in ledger["roles"].items():
        if role in EXPECTED:
            archive_entry=added["merged_projections"][role]
            checked(archive_entry["file"]==entry["file"] and entry["status"]=="unresolved")
            member=result/archive_entry["file"]
            checksum=archive_entry["sha256"]
            entry["sha256"]=checksum
        elif entry["file"] is not None:
            member=previous/"authority"/entry["file"]
            checksum=entry["sha256"]
        else:
            continue
        output=stage/"authority"/member.name
        checked(output.name==entry["file"] and not output.exists() and not member.is_symlink() and
                sha256(member.read_bytes()).hexdigest()==checksum)
        shutil.copyfile(member,output)
        output.chmod(0o600)
    body=(json.dumps(ledger,sort_keys=True,separators=(",",":"))+"\n").encode()
    target=stage/"authority/history.json"
    with target.open("xb") as handle:
        handle.write(body)
    print(sha256(body).hexdigest())


if __name__=="__main__":
    os.umask(0o077)
    main()

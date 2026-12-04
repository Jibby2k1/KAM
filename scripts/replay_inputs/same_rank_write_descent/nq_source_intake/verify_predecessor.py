"""Admit the completed NQ prefix27 CPU release without decoding private pointers."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from subprocess import check_output


RESERVATION_JOB = "54250303"
ACQUISITION_JOB = "54254360"
ROLE = "prefix27_unscored_confirmation"
STUDY = "kam-nq-publisher-train-prefix27-roster-v1"
PROTOCOL = "689277e64f06b603eaa96fd6f931324fca84bf9f47116c6622d8ae52c4ca94ca"
PUBLISHER = "e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739"
CAPACITY = "4fd99dab15ece1db7e4c44987913b63bf07d9cbb6a9f08e0f1c2a6ebf15cd47c"
SEAL = "812816c563c8aa5073065ab31638759f6741886254c166584dc1f17f045e3261"
HISTORY = "15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b"
KEY_DOMAIN = b"kam:nq:publisher-train:prefix27-roster:v1:membership-key:"
DIGEST = re.compile(r"[a-f0-9]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable_file(path, *, private, size_limit, keep):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        item = os.fstat(stream.fileno())
        require(item.st_uid == os.geteuid() and stat.S_ISREG(item.st_mode) and item.st_nlink == 1
                and 0 < item.st_size <= size_limit and (not private or stat.S_IMODE(item.st_mode) == 0o600),
                "predecessor sealed file owner, mode or extent differs")
        checksum = sha256()
        parts, counted = [], 0
        for block in iter(lambda: stream.read(1 << 16), b""):
            counted += len(block)
            require(counted <= item.st_size,"predecessor file grew during verification")
            checksum.update(block)
            if keep:
                parts.append(block)
        final = os.fstat(stream.fileno())
        require(counted == item.st_size and (item.st_mtime_ns,item.st_ctime_ns,item.st_size) ==
                (final.st_mtime_ns,final.st_ctime_ns,final.st_size),"predecessor file changed during verification")
        return checksum.hexdigest(), (b"".join(parts) if keep else None)


def job_completed(job, owner):
    output = check_output(["sacct","--allocations","--jobs",job,"--noheader","--parsable2",
                           "--format","JobIDRaw,State,ExitCode,User,Account,Partition,ReqTRES"], text=True)
    rows = output.splitlines()
    require(len(rows) == 1, "missing exact predecessor Slurm allocation")
    fields = rows[0].split("|")
    require(len(fields) == 7 and fields[:6] == [job,"COMPLETED","0:0",owner,"uf-dsi","hpg-default"]
            and "gres/" not in fields[6] and "gpu" not in fields[6],
            "predecessor must be a successful exact owner CPU job")


def verify(root, owner):
    for job in (RESERVATION_JOB, ACQUISITION_JOB):
        job_completed(job,owner)
    base = root/"kam_nq_source_roster_prefix27_results_v1"
    roster = base/f"roster-{RESERVATION_JOB}"
    info = roster.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "prior reservation directory is not owner-private")
    safe_pin, payload = stable_file(roster/"reservation.safe.json",private=True,size_limit=1<<20,keep=True)
    _, commit_line = stable_file(root/"kam_nq_source_roster_prefix27_logs_v1"/f"roster-{RESERVATION_JOB}.out",
                                 private=False,size_limit=1<<20,keep=True)
    release_lines = [line for line in commit_line.splitlines() if line.endswith(b" reservation.safe.json")]
    require(release_lines == [(safe_pin+" reservation.safe.json").encode("ascii")],
            "predecessor aggregate differs from the completed job's exact output commitment")
    safe = json.loads(payload)
    want = {"study":STUDY,"role":ROLE,"role_protocol_sha256":PROTOCOL,"publisher_registry_sha256":PUBLISHER,
            "prefix27_capacity_sha256":CAPACITY,"prior_membership_seal_sha256":SEAL,"history_ledger_sha256":HISTORY,
            "source_capacity_by_width":{"2k-4k":67,"4k-8k":96},"sealed_by_width":{"2k-4k":48,"4k-8k":48},
            "membership_issued":True,"capacity_replayed_exactly":True,"previous_memberships_replayed_exactly":True,
            "complete_original_capacity_receipt_reproduced":True,"predecessor_reserved_components":112,
            "model_run":False,"answer_labels_issued":False,"scoring_authorized":False,
            "held_scores_opened":False,"worker_tokens_materialized":False}
    require(all(type(safe.get(name)) is type(value) and safe[name] == value for name,value in want.items()),
            "predecessor receipt does not establish the completed independent 48+48 role")
    membership_pin, _ = stable_file(roster/"membership.private.json",private=True,size_limit=1<<20,keep=False)
    require(DIGEST.fullmatch(str(safe["membership_sha256"])) and membership_pin == safe["membership_sha256"],
            "protected pointer file differs from the independently pinned receipt")
    _, key = stable_file(base/"authority/roster-key.bin",private=True,size_limit=32,keep=True)
    require(len(key) == 32 and sha256(KEY_DOMAIN+key).hexdigest() == safe["membership_key_sha256"],
            "previous owner key differs from its domain commitment")
    return safe_pin,membership_pin


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--expected",nargs=2,metavar=("SAFE_SHA","MEMBERSHIP_SHA"))
    args = parser.parse_args()
    owner = os.environ["USER"]
    try:
        pins = verify(Path("/blue/uf-dsi")/owner,owner)
        if args.expected is not None:
            require(pins == tuple(args.expected),"independently supplied predecessor pins did not match")
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise SystemExit(f"Prefix27 predecessor verification stopped ({exc}).") from None
    print(*pins)


if __name__ == "__main__":
    main()

"""Stage only exact publisher members 28 through 45 for source-only intake."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from tempfile import NamedTemporaryFile


AUTHORITY = "e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739"
REVISION = "e8103d566bef4154c2c12b17c6095ec5275840cc"
REPOSITORY = "google-research-datasets/natural_questions"
DOMAIN = "kam:nq:publisher-train:fresh-source:v1:shard:"
BASE = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
FIRST_RANK, LAST_RANK = 28, 45
NEW_BYTES = 3_495_381_070
TOTAL_BYTES = 8_755_658_407
PUBLISHER_PATH = re.compile(r"default/train-[0-9]{5}-of-00287\.parquet")
DIGEST = re.compile(r"[a-f0-9]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def member_registry(path):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == AUTHORITY, "unexpected publisher registry bytes")
    value = json.loads(content)
    require((value["revision"], value["repository"], value["rank_domain"], value["split"],
             value["canonical_configuration"]) == (REVISION, REPOSITORY, DOMAIN, "train", "default"),
            "unexpected publisher metadata")
    rows = value["files"]
    require(len(rows) == len({row["path"] for row in rows}) == 287
            and all(PUBLISHER_PATH.fullmatch(row["path"]) and DIGEST.fullmatch(row["sha256"])
                    and type(row["bytes"]) is int and row["bytes"] > 0 for row in rows),
            "invalid official member roster")
    ranked = sorted(rows, key=lambda row: sha256((DOMAIN + Path(row["path"]).name).encode("ascii")).digest())
    require([row["path"] for row in ranked[:24]] == value["ranked_first_twenty_four"],
            "original metadata rank changed")
    new = ranked[FIRST_RANK - 1:LAST_RANK]
    require(sum(row["bytes"] for row in ranked[:LAST_RANK]) == TOTAL_BYTES
            and sum(row["bytes"] for row in new) == NEW_BYTES,
            "registered source byte ceiling changed")
    return tuple(ranked[:LAST_RANK])


def private_directory(directory):
    info = directory.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not (info.st_mode & 0o077),
            "source stage requires an ordinary owner-only directory")


def verify_member(path, member):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
                and not (info.st_mode & 0o077) and info.st_size == member["bytes"]
                and file_digest(stream, "sha256").hexdigest() == member["sha256"],
                "publisher member failed owner custody, size or content hash")


def acquire_member(directory, member):
    destination = directory / Path(member["path"]).name
    if os.path.lexists(destination):
        verify_member(destination, member)
        return
    with NamedTemporaryFile(prefix=f".{destination.name}.", dir=directory) as temporary:
        subprocess.run(
            ["curl", "--disable", "--silent", "--show-error", "--fail", "--location",
             "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "30",
             "--max-time", "600", "--retry", "2", "--retry-delay", "2", "--max-filesize",
             str(member["bytes"]), "--output", temporary.name, f"{BASE}/{member['path']}?download=true"],
            check=True,
        )
        verify_member(Path(temporary.name), member)
        os.link(temporary.name, destination)
    verify_member(destination, member)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--authority", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--directory", type=Path)
    args = cli.parse_args()
    selected = member_registry(args.authority)[FIRST_RANK - 1:]
    if args.list:
        for rank, member in enumerate(selected, start=FIRST_RANK):
            print(rank, member["path"], member["bytes"], member["sha256"])
        return
    private_directory(args.directory)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda member: acquire_member(args.directory, member), selected))
    print(f"Authenticated {len(selected)} publisher members ({NEW_BYTES} compressed bytes).")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage the pinned contextual-geometry experiment without checkpoint bytes."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from shutil import copyfile
import subprocess
import tarfile

from verify_public import BASE, digest, read, require, verify_files


def upstream(repo, lock, commit):
    prefix = "pinned/"
    want = {name.removeprefix(prefix): value for name, value in lock["upstream_sha256"].items()}
    require(len(want) == len(lock["upstream_sha256"]), "Ambiguous archive filenames")
    for name in want:
        path = PurePosixPath(name)
        require(name and not path.is_absolute() and ".." not in path.parts, "Invalid locked archive path")
    payload = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=tar", commit, "--", *want])
    result = {}
    with tarfile.open(fileobj=BytesIO(payload), mode="r:") as archive:
        for member in archive:
            if member.isdir():
                continue
            require(member.isfile() and member.name in want and member.name not in result,
                    "Unexpected archive member")
            content = archive.extractfile(member).read()
            require(sha256(content).hexdigest() == want[member.name], "Upstream code hash differs")
            result[member.name] = content
    require(set(want) == set(result), "Some pinned upstream files are absent")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    repo = args.repo.expanduser().resolve()
    require(not output.is_relative_to(repo) and not output.exists(), "Choose a fresh path outside the checkout")
    verify_files()
    plan = read(BASE / "protocol.json")
    lock = read(BASE / "execution-lock.json")
    source = upstream(repo, lock, plan["upstream_commit"])
    output.mkdir(mode=0o700)
    for name, data in source.items():
        path = output / "pinned" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name in ("runner.py", "run_wave.py", "collect.py", "protocol.json", "execution-lock.json"):
        copyfile(BASE / name, output / name)
    require(digest(output / "runner.py") == lock["runner_sha256"], "Staged runner differs")
    print(f"Staged and verified {len(source)} upstream source members.")


if __name__ == "__main__":
    main()

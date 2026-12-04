"""Seal the two exact official Census archives without decoding any member."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import HTTPRedirectHandler, Request, build_opener
import os

import census_capacity as census


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise ValueError("publisher redirected away from the registered archive URL")


def acquire_one(root, authority):
    url = authority["archive_url"]
    target = root / authority["archive_name"]
    census.require(not os.path.lexists(target), "archive publication would overwrite an existing byte commitment")
    size = authority["archive_bytes"]
    req = Request(url, headers={"Accept-Encoding": "identity",
                                "If-Unmodified-Since": authority["last_modified"]})
    with build_opener(NoRedirect()).open(req, timeout=90) as response:
        census.require(response.status == 200 and response.url == url
                       and response.headers.get_all("Content-Length") == [str(size)]
                       and response.headers.get_all("Last-Modified") == [authority["last_modified"]]
                       and response.headers.get("Content-Encoding", "identity") == "identity",
                       "complete publisher archive HTTP metadata changed")
        checksum = sha256()
        remaining = size
        with NamedTemporaryFile(dir=root, prefix=".owner-archive-") as temp:
            while remaining:
                packet = response.read(min(remaining, 1024 * 1024))
                census.require(bool(packet), "publisher archive response stopped before its exact byte count")
                checksum.update(packet)
                temp.write(packet)
                remaining -= len(packet)
            census.require(response.read(1) == b"", "publisher response exceeds the fixed archive extent")
            temp.flush()
            os.fsync(temp.fileno())
            checksum_pin = checksum.hexdigest()
            approved = {name: authority[name] for name in ("archive_name", "archive_bytes", "last_modified")}
            approved["archive_sha256"] = checksum_pin
            with census._owner_file(Path(temp.name), size) as (stream, status):
                census._authenticate_archive(stream, status, authority, approved)
            os.link(temp.name, target, follow_symlinks=False)
    return approved


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--archive-dir", type=Path, required=True)
    cli.add_argument("--acquisition", type=Path, required=True)
    args = cli.parse_args()
    lock = census._lock(census.ROOT / "SOURCE_LOCK.json")
    census._owner_dir(args.archive_dir)
    census._owner_dir(args.acquisition.parent)
    census.require(not os.path.lexists(args.acquisition), "acquisition receipt must be new")
    states = lock["states"]
    with ThreadPoolExecutor(max_workers=2) as threads:
        pending = {name: threads.submit(acquire_one, args.archive_dir, auth) for name, auth in states.items()}
        approved = {name: result.result() for name, result in pending.items()}
    receipt = {"study": census.ACQUISITION, "source_lock_sha256": census.LOCK_SHA256,
               "states": approved, "record_members_opened": False}
    census._publish(args.acquisition, receipt)
    print(census.digest(args.acquisition.read_bytes()), args.acquisition.name, flush=True)


if __name__ == "__main__":
    main()

"""Verify and acquire the exact NCG training leaves admitted by the published lock."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import secrets
import stat
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from build_metadata_lock import EXPECTED, REVISION, SAFE_PATH, SHA1, TREE, git_oid, identity, payload_type, unique_object


LOCK_PIN = "11f0a981138543f8894e1b21e38d9cb558f7b66c8dcb39eebae613f7acaf1faa"
PROTOCOL_PIN = "fd06bae290bb1a9d1fd91746c3d773bf65f4796da6f1e09159acac684311291c"
STUDY = "kam-ncg-publisher-train-source-only-v1"
URL_BASE = f"https://raw.githubusercontent.com/ncg-task/training-data/{REVISION}/"
SNAPSHOT = "snapshot.private.json"
LOCK_FILE = ".ncg-acquisition.lock"
MAX_WORKERS = 4
ATTEMPTS = 3
RETRY_CODES = {408, 429, 500, 502, 503, 504}
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class SourceStop(ValueError):
    """A fixed diagnostic category with no source paths or payload detail."""


def require(condition, reason):
    if not condition:
        raise SourceStop(reason)


def digest(data):
    return sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode("ascii")


def strict_json(data):
    try:
        return json.loads(data.decode("utf-8", errors="strict"), object_pairs_hook=unique_object)
    except (TypeError, ValueError, RecursionError):
        raise SourceStop("invalid_json") from None


def bounded(path, max_bytes, expected_sha):
    require(valid_sha(expected_sha), "missing_independent_pin")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    require(len(data) <= max_bytes and digest(data) == expected_sha, "metadata_digest_mismatch")
    return data


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class Leaf:
    path: str
    kind: str
    size: int
    git_sha1: str


@dataclass(frozen=True)
class Authority:
    protocol_sha256: str
    lock_sha256: str
    allowlist_sha256: str
    papers_sha256: str
    leaves: tuple
    papers: dict


def table_rows(raw, columns):
    try:
        text = raw.decode("ascii")
    except UnicodeError:
        raise SourceStop("bad_metadata_table") from None
    require(text.endswith("\n") and "\r" not in text, "bad_metadata_table")
    reader = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
    require(next(reader, None) == columns, "bad_metadata_table_header")
    rows = list(reader)
    require(all(len(row) == len(columns) for row in rows), "bad_metadata_table_width")
    require([row[0] for row in rows] == sorted({row[0] for row in rows}), "bad_metadata_table_order")
    return rows


def source_authority(folder, protocol, protocol_pin, lock_pin):
    require(protocol_pin == PROTOCOL_PIN, "unexpected_source_prospect_pin")
    bounded(protocol, 50_000, protocol_pin)
    require(lock_pin == LOCK_PIN, "unexpected_train_lock_pin")
    lock = strict_json(bounded(folder / "SOURCE_LOCK.json", 8_000, lock_pin))
    require(lock.get("study") == STUDY and lock.get("git_commit") == REVISION
            and lock.get("git_root_tree_sha1") == TREE and lock.get("raw_base_for_allowlisted_paths_only") == URL_BASE,
            "unexpected_publisher_identity")
    allowlist = lock["allowlist"]
    refs = lock["paper_refs_metadata_only"]
    require(allowlist["filename"] == "TRAIN_PAYLOADS.tsv" and refs["filename"] == "TRAIN_PAPERS.tsv",
            "unexpected_metadata_names")
    paths = table_rows(
        bounded(folder / "TRAIN_PAYLOADS.tsv", 400_000, allowlist["sha256"]),
        ["path", "kind", "git_mode", "bytes", "git_blob_sha1"],
    )
    paper_rows = table_rows(
        bounded(folder / "TRAIN_PAPERS.tsv", 30_000, refs["sha256"]),
        ["directory", "filename_stem", "identity_hint_type", "identity_hint"],
    )
    papers = {}
    for directory, stem, namespace, hint in paper_rows:
        require(SAFE_PATH.fullmatch(directory) and len(directory.split("/")) == 2
                and all(part not in (".", "..") for part in directory.split("/"))
                and identity(stem) == (namespace, hint), "invalid_locked_paper")
        papers[directory] = (stem, namespace, hint)
    check_counts = Counter()
    check_sizes = Counter()
    leaves = []
    paper_shapes = {directory: Counter() for directory in papers}
    for path, kind, mode, size, git_sha in paths:
        parts = path.split("/")
        directory = "/".join(parts[:2])
        require(SAFE_PATH.fullmatch(path) and all(part not in (".", "..") for part in parts)
                and directory in papers and mode == "100644" and kind in EXPECTED
                and kind == payload_type(parts) and SHA1.fullmatch(git_sha)
                and size.isdecimal() and len(size) <= 7 and int(size) > 0, "invalid_locked_leaf")
        if kind == "native_stanza":
            require(parts[-1] == papers[directory][0] + "-Stanza-out.txt", "locked_native_basename_mismatch")
        paper_shapes[directory][kind] += 1
        check_counts[kind] += 1
        check_sizes[kind] += int(size)
        leaves.append(Leaf(path, kind, int(size), git_sha))
    require(len(papers) == 237 and len(leaves) == allowlist["files"] == 2_811
            and sum(check_sizes.values()) == allowlist["bytes"] == 9_818_836
            and {k: (check_counts[k], check_sizes[k]) for k in check_counts} == EXPECTED
            and all(set(counts) == set(EXPECTED) and counts["native_stanza"] == counts["sentences"]
                    == counts["entities"] == 1 and counts["info_units"] == counts["triples"]
                    for counts in paper_shapes.values()), "locked_inventory_mismatch")
    return Authority(protocol_pin, lock_pin, allowlist["sha256"], refs["sha256"], tuple(leaves), papers)


def admit_rights(path, pin, authority):
    raw = read_private_path(path, 24_000)
    require(valid_sha(pin) and digest(raw) == pin, "rights_receipt_digest_mismatch")
    receipt = strict_json(raw)
    require(isinstance(receipt, dict) and set(receipt) == {
        "study", "protocol_sha256", "lock_sha256", "allowlisted_internal_census",
        "annotation_terms_basis", "processed_text_terms_basis",
    } and receipt["study"] == STUDY + "-rights-admission-v1"
        and receipt["protocol_sha256"] == authority.protocol_sha256 and receipt["lock_sha256"] == authority.lock_sha256
        and receipt["allowlisted_internal_census"] is True
        and all(isinstance(receipt[k], str) and 0 < len(receipt[k]) <= 2_000
                for k in ("annotation_terms_basis", "processed_text_terms_basis")), "rights_scope_unavailable")
    return pin


def check_owner(fd, kind):
    info = os.fstat(fd)
    expected_mode = 0o700 if kind == "directory" else 0o600
    is_correct_kind = stat.S_ISDIR(info.st_mode) if kind == "directory" else stat.S_ISREG(info.st_mode)
    require(is_correct_kind and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == expected_mode
            and (kind == "directory" or info.st_nlink == 1), "invalid_owner_custody")


def open_root(path, *, create=False):
    path = Path(path)
    require(path.is_absolute() and path == path.resolve(), "owner_path_must_be_absolute_and_canonical")
    if create:
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
    try:
        fd = os.open(path, DIR_FLAGS)
    except OSError:
        raise SourceStop("owner_root_unavailable") from None
    try:
        check_owner(fd, "directory")
    except Exception:
        os.close(fd)
        raise
    return fd


def parent_dir(root, relative, *, create=False):
    fd = os.dup(root)
    try:
        for part in relative.split("/")[:-1]:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
            check_owner(fd, "directory")
        return fd
    except Exception:
        os.close(fd)
        raise


def private_read(fd, name, limit):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as stream:
        check_owner(stream.fileno(), "file")
        data = stream.read(limit + 1)
    require(len(data) <= limit, "owner_file_exceeds_bound")
    return data


def read_private_path(path, limit):
    fd = open_root(path.parent)
    try:
        return private_read(fd, path.name, limit)
    finally:
        os.close(fd)


def publish_file(fd, name, data):
    temp = ".ncg-tmp-" + secrets.token_hex(12)
    try:
        with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd),
                       "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    finally:
        try:
            os.unlink(temp, dir_fd=fd)
        except FileNotFoundError:
            pass


def verify_leaf(leaf, data):
    require(len(data) == leaf.size, "publisher_size_mismatch")
    require(git_oid("blob", data) == leaf.git_sha1, "publisher_blob_mismatch")
    return digest(data)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        raise SourceStop("publisher_redirect_forbidden")


def https_opener(url):
    require(url.startswith(URL_BASE), "publisher_origin_mismatch")
    request = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "KAM-NCG-source-census"})
    return build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=15)


def fetch_leaf(leaf, *, opener=https_opener, pause=sleep):
    url = URL_BASE + leaf.path
    for attempt in range(ATTEMPTS):
        try:
            with opener(url) as response:
                require(response.status == 200 and response.geturl() == url, "publisher_response_mismatch")
                encoding = response.headers.get_all("Content-Encoding", [])
                require(encoding in ([], ["identity"]), "publisher_content_encoding")
                length = response.headers.get_all("Content-Length", [])
                require(length in ([], [str(leaf.size)]), "publisher_declared_size_mismatch")
                received = bytearray()
                deadline = monotonic() + 45
                while len(received) <= leaf.size:
                    require(monotonic() < deadline, "publisher_body_deadline")
                    chunk = response.read1(min(65_536, leaf.size + 1 - len(received)))
                    if not chunk:
                        break
                    received.extend(chunk)
                require(monotonic() < deadline, "publisher_body_deadline")
                data = bytes(received)
                verify_leaf(leaf, data)
                return data
        except HTTPError as exc:
            exc.close()
            if exc.code not in RETRY_CODES:
                raise SourceStop("publisher_http_stop") from None
        except (URLError, TimeoutError, ConnectionError):
            pass
        if attempt + 1 < ATTEMPTS:
            pause(2 ** attempt)
    raise SourceStop("publisher_retries_exhausted")


def require_exact_tree(fd, paths, *, extras=()):
    expected = {}
    for path in paths:
        node = expected
        parts = path.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = None
    for path in extras:
        expected[path] = None

    def walk(handle, node):
        actual = set(os.listdir(handle))
        require(actual <= set(node), "unexpected_owner_snapshot_entry")
        for name in sorted(actual):
            if node[name] is not None:
                child = os.open(name, DIR_FLAGS, dir_fd=handle)
                try:
                    check_owner(child, "directory")
                    walk(child, node[name])
                finally:
                    os.close(child)
            else:
                file_info = os.stat(name, dir_fd=handle, follow_symlinks=False)
                require(stat.S_ISREG(file_info.st_mode) and file_info.st_nlink == 1
                        and file_info.st_uid == os.getuid() and stat.S_IMODE(file_info.st_mode) == 0o600,
                        "invalid_owner_custody")

    walk(fd, expected)


def snapshot_object(authority, rights_pin, rows):
    return {
        "study": STUDY + "-snapshot-v1", "complete": True,
        "protocol_sha256": authority.protocol_sha256, "lock_sha256": authority.lock_sha256,
        "allowlist_sha256": authority.allowlist_sha256, "papers_sha256": authority.papers_sha256,
        "rights_sha256": rights_pin, "git_commit": REVISION, "git_root_tree_sha1": TREE, "rows": rows,
    }


def acquire(root, authority, rights_pin, *, jobs=MAX_WORKERS, fetch=fetch_leaf, offline=False):
    require(type(jobs) is int and 1 <= jobs <= MAX_WORKERS, "invalid_parallelism")
    require(valid_sha(rights_pin), "rights_receipt_digest_mismatch")
    root_fd = open_root(root, create=not offline)
    lock_fd = None
    paths = [leaf.path for leaf in authority.leaves]
    try:
        lock_fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600, dir_fd=root_fd)
        require_exact_tree(root_fd, paths, extras=(LOCK_FILE, SNAPSHOT))
        existing_manifest = SNAPSHOT in os.listdir(root_fd)

        def one(leaf):
            fd = parent_dir(root_fd, leaf.path, create=not offline and not existing_manifest)
            name = leaf.path.rsplit("/", 1)[-1]
            try:
                try:
                    data = private_read(fd, name, leaf.size)
                except FileNotFoundError:
                    require(not offline and not existing_manifest, "sealed_or_offline_leaf_missing")
                    data = fetch(leaf)
                    verify_leaf(leaf, data)
                    publish_file(fd, name, data)
                return {"path": leaf.path, "sha256": verify_leaf(leaf, data)}
            finally:
                os.close(fd)

        # Fixed small waves avoid dispatching the whole tree after a first fatal error.
        rows = []
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for start in range(0, len(authority.leaves), jobs):
                rows.extend(pool.map(one, authority.leaves[start:start + jobs]))
        data = canonical(snapshot_object(authority, rights_pin, rows))
        if existing_manifest:
            require(private_read(root_fd, SNAPSHOT, 700_000) == data, "sealed_manifest_drift")
        else:
            require(not offline, "offline_snapshot_missing")
            publish_file(root_fd, SNAPSHOT, data)
        return {
            "study": STUDY + "-acquisition-v1", "complete": True, "all_blob_shas_exact": True,
            "protocol_sha256": authority.protocol_sha256, "lock_sha256": authority.lock_sha256,
            "allowlist_sha256": authority.allowlist_sha256, "papers_sha256": authority.papers_sha256,
            "rights_sha256": rights_pin, "snapshot_sha256": digest(data),
            "files": len(rows), "bytes": sum(leaf.size for leaf in authority.leaves),
            "counts_by_kind": dict(Counter(leaf.kind for leaf in authority.leaves)),
        }
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
            os.unlink(LOCK_FILE, dir_fd=root_fd)
        os.close(root_fd)


def verified_snapshot(root, authority, rights_pin, snapshot_pin):
    fd = open_root(root)
    try:
        require_exact_tree(fd, [leaf.path for leaf in authority.leaves], extras=(SNAPSHOT,))
        raw = private_read(fd, SNAPSHOT, 700_000)
        require(valid_sha(snapshot_pin) and digest(raw) == snapshot_pin, "snapshot_digest_mismatch")
        payloads = {}
        rows = []
        for leaf in authority.leaves:
            parent = parent_dir(fd, leaf.path)
            try:
                data = private_read(parent, leaf.path.rsplit("/", 1)[-1], leaf.size)
            finally:
                os.close(parent)
            rows.append({"path": leaf.path, "sha256": verify_leaf(leaf, data)})
            payloads[leaf.path] = data
        require(raw == canonical(snapshot_object(authority, rights_pin, rows)), "sealed_manifest_drift")
        return payloads
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--rights", type=Path, required=True)
    parser.add_argument("--rights-sha256", required=True)
    parser.add_argument("--owner-root", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        authority = source_authority(args.metadata, args.protocol, args.protocol_sha256, args.lock_sha256)
        rights_pin = admit_rights(args.rights, args.rights_sha256, authority)
        print(canonical(acquire(args.owner_root, authority, rights_pin, jobs=args.jobs,
                                offline=args.verify_only)).decode("ascii"), end="")
    except SourceStop as exc:
        parser.exit(2, f"NCG acquisition stopped ({exc}).\n")
    except OSError:
        parser.exit(2, "NCG acquisition stopped (owner storage or network I/O).\n")


if __name__ == "__main__":
    main()

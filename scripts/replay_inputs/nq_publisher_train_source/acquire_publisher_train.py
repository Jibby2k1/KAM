"""Bounded acquisition of the exact frozen NQ publisher-train prefixes."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPSConnection, IncompleteRead, RemoteDisconnected
from pathlib import Path
import errno
import fcntl
import json
import os
import re
import socket
import stat
from tempfile import NamedTemporaryFile, mkstemp
from time import monotonic, sleep


ORIGIN = "storage.googleapis.com"
PATH_PREFIX = "/natural_questions/v1.0/train/"
SOURCE = f"https://{ORIGIN}{PATH_PREFIX}"
STUDY = "kam-nq-publisher-train-acquisition-v1"
PROSPECT_SHA256 = "87c23714f98879fc61d8348ea19693d9be8638b12603ee6141bb7a0508fe9e86"
DOMAIN = "kam:nq:publisher-train:fresh-source:v1:shard:"
PREFIXES = (2, 4, 6)
TRANSIENT = frozenset((408, 429, 500, 502, 503, 504))
TRIES, CHUNK, TIMEOUT, BODY_DEADLINE = 3, 1 << 20, 45, 1200
GENERATION = re.compile(r"[1-9][0-9]{0,19}\Z")
DECIMAL = re.compile(r"[0-9]{1,20}\Z")


@dataclass(frozen=True)
class Shard:
    basename: str
    compressed_bytes: int
    sha256: str


SHARDS = (
    Shard("nq-train-21.jsonl.gz", 890472815, "c8d0b1f4cdf78fd658185e92bf1ece16fd16cdde4d27da5221d1a37688ee935e"),
    Shard("nq-train-29.jsonl.gz", 872982425, "cb3c96df23bbb9097b61ce1a524c3eb375165404da72d9f0a51eff9744d75643"),
    Shard("nq-train-37.jsonl.gz", 894411832, "bcbf932a71ef07f0217a2620ec395854c2f200e18829c2f28400e52ad9799aaf"),
    Shard("nq-train-07.jsonl.gz", 838940867, "7d1ee955d5a8dee1dc024e7b6a278314c85514f046d40d56ad5f1c2bb1fd794a"),
    Shard("nq-train-14.jsonl.gz", 892523839, "7f28f63e565bfa3b9013a62000da6e070c2cdd2aa6f9fc5cfb14365a1a98ab0f"),
    Shard("nq-train-03.jsonl.gz", 885313666, "272b2fcdc37cf23ab4bcdf831a84e3b755da066ad4727cdded57a383a18f45de"),
)


class AcquisitionError(ValueError):
    pass


class RetryableTransport(RuntimeError):
    pass


def require(ok, detail):
    if not ok:
        raise AcquisitionError(detail)


def check_registry():
    official = [f"nq-train-{index:02d}.jsonl.gz" for index in range(50)]
    order = sorted(official, key=lambda name: sha256((DOMAIN + name).encode("ascii")).digest())
    require([shard.basename for shard in SHARDS] == order[:6]
            and sum(shard.compressed_bytes for shard in SHARDS[:2]) == 1763455240
            and sum(shard.compressed_bytes for shard in SHARDS) == 5274645444,
            "compiled shard roster, ordering, or byte ceiling differs from the frozen registry")


def source_identity(shard):
    return {"basename": shard.basename, "compressed_bytes": shard.compressed_bytes, "sha256": shard.sha256}


def generation_or_none(value):
    return value is None or (type(value) is str and GENERATION.fullmatch(value) is not None)


def header_once(headers, field):
    values = [value.strip() for name, value in headers if name.lower() == field]
    require(len(values) <= 1, f"duplicate {field} header")
    return values[0] if values else None


def response_generation(response, shard):
    if response.status in TRANSIENT:
        raise RetryableTransport(f"HTTP {response.status}")
    require(response.status == 200, f"{shard.basename}: expected HTTP 200 from the fixed publisher origin")
    headers = response.getheaders()
    size = header_once(headers, "content-length")
    require(size is not None and DECIMAL.fullmatch(size) is not None and int(size) == shard.compressed_bytes,
            f"{shard.basename}: publisher length does not match the frozen compressed byte size")
    require(header_once(headers, "content-range") is None and header_once(headers, "transfer-encoding") is None,
            f"{shard.basename}: expected one complete length-delimited object")
    encoding = header_once(headers, "content-encoding")
    require(encoding is None or encoding.lower() in ("identity", "gzip"),
            f"{shard.basename}: unexpected transport encoding")
    generation = header_once(headers, "x-goog-generation")
    require(generation_or_none(generation), f"{shard.basename}: malformed object generation")
    return generation


class OfficialHTTPS:
    @contextmanager
    def request(self, shard, method, generation=None):
        require(shard in SHARDS and method in ("HEAD", "GET") and generation_or_none(generation),
                "network acquisition only accepts the registered publisher objects")
        suffix = f"?generation={generation}" if generation is not None else ""
        # HTTPSConnection does not follow redirects or decompress payloads.
        # Request the archived compressed bytes explicitly to prevent GCS transcoding.
        endpoint = HTTPSConnection(ORIGIN, timeout=TIMEOUT)
        try:
            endpoint.request(method, PATH_PREFIX + shard.basename + suffix,
                             headers={"Accept-Encoding": "gzip", "Cache-Control": "no-transform"})
            yield endpoint.getresponse()
        finally:
            endpoint.close()


def retry(shard, action, wait):
    for attempt in range(TRIES):
        try:
            return action()
        except (RetryableTransport, TimeoutError, ConnectionError, IncompleteRead, RemoteDisconnected, socket.gaierror) as failure:
            if attempt + 1 == TRIES:
                raise AcquisitionError(f"{shard.basename}: transport failed after {TRIES} attempts") from failure
            wait(2. ** attempt)


def owner_directory(path):
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "output must be an owner-only ordinary directory")


@contextmanager
def owner_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid(), f"invalid owner-local file: {path.name}")
        yield stream, info


@contextmanager
def directory_lock(path):
    fd = os.open(path / ".nq-publisher-train.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "the acquisition lock is not owner-local")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EAGAIN, errno.EACCES):
                raise AcquisitionError("another acquisition holds the selected owner directory") from error
            raise
        yield


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def publish_once(path, payload):
    if os.path.lexists(path):
        with owner_file(path) as (stream, info):
            require(info.st_size == len(payload) and stream.read(len(payload) + 1) == payload,
                    f"existing sealed commitment differs: {path.name}")
        return
    with NamedTemporaryFile(prefix=".nq-meta-", dir=path.parent) as staged:
        staged.write(payload)
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, path)


def verify_cached(path, shard):
    with owner_file(path) as (stream, info):
        require(info.st_size == shard.compressed_bytes, f"{shard.basename}: cached compressed size differs")
        digest = sha256()
        remaining = shard.compressed_bytes
        while remaining:
            block = stream.read(min(CHUNK, remaining))
            require(bool(block), f"{shard.basename}: cached file was truncated during verification")
            remaining -= len(block)
            digest.update(block)
        require(not stream.read(1) and digest.hexdigest() == shard.sha256, f"{shard.basename}: cached SHA-256 differs")


def metadata_path(output, shard):
    return output / f".{shard.basename}.metadata.safe.json"


def transfer_path(output, shard):
    return output / f".{shard.basename}.transfer.safe.json"


def read_sidecar(path):
    with owner_file(path) as (stream, info):
        require(0 < info.st_size <= 8192, f"unexpected sidecar size: {path.name}")
        payload = stream.read(8193)
    value = json.loads(payload)
    require(type(value) is dict and canonical(value) == payload, f"invalid canonical sidecar: {path.name}")
    return value


def metadata_identity(shard):
    return {"study": STUDY + "-head", "origin": SOURCE, **source_identity(shard)}


def cached_metadata(output, shard):
    path = metadata_path(output, shard)
    if not os.path.lexists(path):
        return None
    value = read_sidecar(path)
    expected = metadata_identity(shard)
    require(set(value) == set(expected) | {"generation"} and all(value[key] == item for key, item in expected.items())
            and generation_or_none(value["generation"]), f"{shard.basename}: sealed HEAD identity differs")
    return value


def new_metadata(transport, shard, wait):
    def request():
        with transport.request(shard, "HEAD") as response:
            return {**metadata_identity(shard), "generation": response_generation(response, shard)}
    return retry(shard, request, wait)


def read_transfer(output, shard, metadata):
    path = transfer_path(output, shard)
    if not os.path.lexists(path):
        return None
    value = read_sidecar(path)
    require(metadata is not None, f"{shard.basename}: transfer commitment has no sealed HEAD")
    expected = {"study": STUDY + "-get", **source_identity(shard), "metadata_sha256": sha256(canonical(metadata)).hexdigest()}
    require(set(value) == set(expected) | {"generation"} and all(value[key] == item for key, item in expected.items())
            and generation_or_none(value["generation"])
            and (metadata["generation"] is None or value["generation"] == metadata["generation"]),
            f"{shard.basename}: sealed transfer identity differs")
    return value


def fetch(output, transport, shard, metadata, wait):
    generation = metadata["generation"]
    destination = output / shard.basename

    def download():
        fd, private = mkstemp(prefix=".nq-object-", dir=output)
        staged = Path(private)
        try:
            with os.fdopen(fd, "wb") as stream:
                with transport.request(shard, "GET", generation) as response:
                    published_generation = response_generation(response, shard)
                    require(generation is None or generation == published_generation,
                            f"{shard.basename}: transfer did not return the sealed generation")
                    digest = sha256()
                    remaining = shard.compressed_bytes
                    deadline = monotonic() + BODY_DEADLINE
                    while remaining:
                        if monotonic() > deadline:
                            raise RetryableTransport("bounded body transfer deadline exceeded")
                        data = response.read1(min(CHUNK, remaining))
                        if not data:
                            raise RetryableTransport("truncated response body")
                        require(len(data) <= remaining, f"{shard.basename}: response exceeded the frozen byte cap")
                        remaining -= len(data)
                        stream.write(data)
                        digest.update(data)
                    require(not response.read(1), f"{shard.basename}: response exceeded the frozen byte cap")
                    require(digest.hexdigest() == shard.sha256, f"{shard.basename}: publisher SHA-256 differs")
                stream.flush()
                os.fsync(stream.fileno())
            require(not os.path.lexists(destination), f"{shard.basename}: owner destination appeared during transfer")
            os.rename(staged, destination)
        finally:
            staged.unlink(missing_ok=True)
        return {"study": STUDY + "-get", **source_identity(shard),
                "metadata_sha256": sha256(canonical(metadata)).hexdigest(), "generation": published_generation}

    observed = retry(shard, download, wait)
    publish_once(transfer_path(output, shard), canonical(observed))


def acquire(output, prefix, jobs, *, transport=None, shards=SHARDS, wait=sleep):
    require(prefix in PREFIXES and type(prefix) is int and type(jobs) is int and jobs in (1, 2)
            and prefix <= len(shards), "only the registered 2/4/6 prefixes and up to two workers are supported")
    transport = OfficialHTTPS() if transport is None else transport
    selected = tuple(shards[:prefix])
    owner_directory(output)
    with directory_lock(output), ThreadPoolExecutor(max_workers=jobs) as workers:
        started = {}
        metadata = {}
        pending = []
        for shard in selected:
            path = output / shard.basename
            if os.path.lexists(path):
                started[shard] = workers.submit(verify_cached, path, shard)
            else:
                pending.append(shard)
            metadata[shard] = cached_metadata(output, shard)
        # Finish checking every existing object before any new network work.
        for request in started.values():
            request.result()

        missing_heads = {shard: workers.submit(new_metadata, transport, shard, wait)
                         for shard in pending if metadata[shard] is None}
        for shard, request in missing_heads.items():
            metadata[shard] = request.result()
        # Every missing object's metadata is durable before the first GET.
        for shard in pending:
            publish_once(metadata_path(output, shard), canonical(metadata[shard]))
            require(read_transfer(output, shard, metadata[shard]) is None,
                    f"{shard.basename}: verified transfer is missing its owner object")
        downloads = [workers.submit(fetch, output, transport, shard, metadata[shard], wait) for shard in pending]
        for request in downloads:
            request.result()
        receipt = {"study": STUDY, "publisher_prefix": SOURCE, "prospect_sha256": PROSPECT_SHA256,
                   "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                   "shard_prefix": prefix, "compressed_bytes": sum(shard.compressed_bytes for shard in selected),
                   "compressed_files_verified": True, "source_rows_opened": False, "objects": []}
        for shard in selected:
            head = metadata[shard]
            observed = read_transfer(output, shard, head)
            receipt["objects"].append({**source_identity(shard), "head_metadata_sealed": head is not None,
                                       "head_generation": head["generation"] if head else None,
                                       "transfer_verified_here": observed is not None,
                                       "transport_generation": observed["generation"] if observed else None})
        path = output / f"acquisition-prefix-{prefix}.safe.json"
        content = canonical(receipt)
        publish_once(path, content)
        return path, sha256(content).hexdigest()


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", type=int, choices=PREFIXES, default=2)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    check_registry()
    path, pin = acquire(args.out, args.prefix, args.jobs)
    print(pin, path.name)


if __name__ == "__main__":
    main()

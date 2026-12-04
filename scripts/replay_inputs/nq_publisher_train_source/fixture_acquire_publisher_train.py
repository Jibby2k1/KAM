"""Generated compressed-byte stand-ins and transports. No fixture uses the network."""

from contextlib import contextmanager
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import acquire_publisher_train as acquisition


DATA = (b"invented compressed bytes A", b"invented compressed bytes B", b"more invented bytes C",
        b"more invented bytes D", b"further invented bytes E", b"further invented bytes F")
MANIFEST = tuple(acquisition.Shard(real.basename, len(raw), sha256(raw).hexdigest())
                 for real, raw in zip(acquisition.SHARDS, DATA))


def rejects(callback, message):
    try:
        callback()
    except (acquisition.AcquisitionError, OSError) as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("accepted an invented invalid acquisition")


class Response:
    def __init__(self, content, generation, *, status=200, length=None, extra=()):
        self.stream = io.BytesIO(content)
        self.status = status
        self.metadata = [("Content-Length", str(len(content) if length is None else length))]
        if generation is not None:
            self.metadata.append(("X-Goog-Generation", generation))
        self.metadata.extend(extra)

    def getheaders(self):
        return self.metadata

    def read1(self, amount):
        return self.stream.read(amount)

    def read(self, amount):
        return self.stream.read(amount)


class InventedTransport:
    def __init__(self, output, *, edit=None, no_generation=False):
        self.output = output
        self.edit = edit
        self.no_generation = no_generation
        self.calls = []
        self.guard = Lock()

    @contextmanager
    def request(self, shard, method, generation=None):
        index = MANIFEST.index(shard)
        ordinary = None if self.no_generation else str(1234567890 + index)
        with self.guard:
            counter = self.calls.count((method, index, generation))
            self.calls.append((method, index, generation))
            pending_heads = [MANIFEST[i] for verb, i, _ in self.calls if verb == "HEAD"]
        if method == "GET":
            assert acquisition.metadata_path(self.output, shard).is_file()
            assert all(acquisition.metadata_path(self.output, member).is_file() for member in pending_heads)
            assert generation == ordinary
        answer = Response(DATA[index], ordinary)
        if self.edit is not None:
            replacement = self.edit(method, index, counter)
            if replacement is not None:
                answer = replacement
        yield answer


def fetch(output, transport, prefix=2, waits=None):
    return acquisition.acquire(output, prefix, 2, transport=transport, shards=MANIFEST,
                               wait=lambda seconds: waits.append(seconds) if waits is not None else None)


def regression():
    acquisition.check_registry()
    with TemporaryDirectory() as directory:
        folder = Path(directory) / "owner"
        fake = InventedTransport(folder)
        receipt, pin = fetch(folder, fake)
        data = json.loads(receipt.read_bytes())
        assert data["source_rows_opened"] is False and data["compressed_files_verified"] is True
        assert data["compressed_bytes"] == sum(x.compressed_bytes for x in MANIFEST[:2])
        assert [x["head_generation"] for x in data["objects"]] == ["1234567890", "1234567891"]
        assert [x["transport_generation"] for x in data["objects"]] == ["1234567890", "1234567891"]
        assert len(fake.calls) == 4 and all(call[0] == "HEAD" for call in fake.calls[:2])
        assert sha256(receipt.read_bytes()).hexdigest() == pin
        for manifest, raw in zip(MANIFEST[:2], DATA[:2]):
            file = folder / manifest.basename
            assert file.read_bytes() == raw and file.stat().st_mode & 0o777 == 0o600
        calls = fake.calls.copy()
        assert fetch(folder, fake) == (receipt, pin) and calls == fake.calls
        extended, _ = fetch(folder, fake, prefix=4)
        assert len(json.loads(extended.read_bytes())["objects"]) == 4
        assert len(fake.calls) == 8 and all(call[1] in (2, 3) for call in fake.calls[4:])

    with TemporaryDirectory() as directory:
        folder = Path(directory) / "owner"
        folder.mkdir(mode=0o700)
        existing = folder / MANIFEST[0].basename
        existing.write_bytes(DATA[0])
        fake = InventedTransport(folder, no_generation=True)
        acquisition.acquire(folder, 2, 1, transport=fake, shards=MANIFEST, wait=lambda _: None)
        empty, observed = json.loads((folder / "acquisition-prefix-2.safe.json").read_bytes())["objects"]
        assert empty["head_metadata_sealed"] is False and empty["transport_generation"] is None
        assert observed["head_metadata_sealed"] is True and observed["transport_generation"] is None
        assert [method for method, i, gen in fake.calls] == ["HEAD", "GET"]


def invalid_and_retry():
    def recover(method, index, counter):
        if index != 0 or counter != 0:
            return None
        if method == "HEAD":
            return Response(b"", None, status=503)
        return Response(DATA[index][:2], "1234567890", length=len(DATA[index]))

    with TemporaryDirectory() as directory:
        folder = Path(directory) / "owner"
        fake = InventedTransport(folder, edit=recover)
        waits = []
        fetch(folder, fake, waits=waits)
        assert waits == [1., 1.]
        assert fake.calls.count(("HEAD", 0, None)) == 2 and fake.calls.count(("GET", 0, "1234567890")) == 2
        assert not list(folder.glob(".nq-object-*"))

    edits = (
        ("publisher length", lambda method, i, _: Response(DATA[i], None, length=200)
         if method == "HEAD" and i == 0 else None),
        ("malformed object generation", lambda method, i, _: Response(DATA[i], "/redirect")
         if method == "HEAD" and i == 0 else None),
        ("publisher SHA-256 differs", lambda method, i, _: Response(b"X" + DATA[i][1:], "1234567890")
         if method == "GET" and i == 0 else None),
        ("sealed generation", lambda method, i, _: Response(DATA[i], "17")
         if method == "GET" and i == 0 else None),
        ("expected HTTP 200", lambda method, i, _: Response(DATA[i], None, status=302) if i == 0 else None),
        ("duplicate content-length", lambda method, i, _: Response(DATA[i], None, extra=[("content-length", "14")])
         if method == "HEAD" and i == 0 else None),
    )
    for pattern, patch in edits:
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "owner"
            fake = InventedTransport(folder, edit=patch)
            rejects(lambda: fetch(folder, fake), pattern)
            assert not (folder / MANIFEST[0].basename).exists()
            assert not (folder / "acquisition-prefix-2.safe.json").exists()
            assert not list(folder.glob(".nq-object-*"))

    for payload, message in ((b"short", "cached compressed size"), (b"X" + DATA[0][1:], "cached SHA-256")):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            shard = folder / MANIFEST[0].basename
            shard.write_bytes(payload)
            fake = InventedTransport(folder)
            rejects(lambda: fetch(folder, fake), message)
            assert fake.calls == [] and shard.read_bytes() == payload

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        outside = folder / "stand-in"
        outside.write_bytes(DATA[0])
        (folder / MANIFEST[0].basename).symlink_to(outside)
        fake = InventedTransport(folder)
        rejects(lambda: fetch(folder, fake), "Too many levels of symbolic links")
        assert fake.calls == []


def fixed_origin():
    calls = []

    class FakeConnection:
        def __init__(self, host, timeout):
            calls.append(("host", host, timeout))

        def request(self, verb, path, headers):
            calls.append((verb, path, headers))

        def getresponse(self):
            return None

        def close(self):
            calls.append(("closed",))

    before = acquisition.HTTPSConnection
    try:
        acquisition.HTTPSConnection = FakeConnection
        transport = acquisition.OfficialHTTPS()
        with transport.request(acquisition.SHARDS[0], "GET", "123") as answer:
            assert answer is None
        assert calls == [("host", "storage.googleapis.com", 45),
                         ("GET", "/natural_questions/v1.0/train/nq-train-21.jsonl.gz?generation=123",
                          {"Accept-Encoding": "gzip", "Cache-Control": "no-transform"}), ("closed",)]
        with_unauthorized_name = acquisition.Shard("../injected", 1, "a" * 64)
        rejects(lambda: transport.request(with_unauthorized_name, "GET").__enter__(), "registered publisher objects")
    finally:
        acquisition.HTTPSConnection = before


if __name__ == "__main__":
    os.umask(0o077)
    regression()
    invalid_and_retry()
    fixed_origin()
    print("Invented metadata barrier, cached reuse, bounded retries, malformed bytes and frozen generation checks passed.")

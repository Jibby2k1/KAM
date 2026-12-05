"""Pinned HTTP-range access to official AVeriTeC training JSON members."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from audit import INPUT, ROOT, source

RELEASE = "fcdcd2bd57148feffa0e574e901c8dc9e7e48876"
TRAIN_HASH = "ae5eda7c42ddf1695ef185a7ba1bc716928f5adf57103e4f78aae5f9afe00f9c"
SHARDS = ("train_0_999.zip", "train_1000_1999.zip", "train_2000_3067.zip")
REMOTE = f"https://huggingface.co/chenxwh/AVeriTeC/resolve/{RELEASE}/data_store/knowledge_store/train"
CACHE = ROOT / "raw" / "archive"
COMPRESSED_LIMIT = 100_000_000
DECOMPRESSED_LIMIT = 375_000_000
TAIL = 131072


def request(shard, span, cap):
    with tempfile.TemporaryDirectory(prefix="averitec-range-") as tmp:
        hdr, data = Path(tmp)/"headers.txt", Path(tmp)/"payload"
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--retry", "2",
                        "--location", "--max-redirs", "3", "--proto", "=https",
                        "--proto-redir", "=https", "--max-time", "55", "--max-filesize", str(cap),
                        "--range", span, "--dump-header", str(hdr), "--output", str(data),
                        f"{REMOTE}/{shard}?download=true"], check=True)
        headers = hdr.read_text(errors="replace")
        matches = re.findall(r"^content-range: bytes (\d+)-(\d+)/(\d+)\s*$", headers,
                             re.MULTILINE | re.IGNORECASE)
        assert re.search(r"^HTTP/\S+ 206\b", headers, re.MULTILINE), "server ignored byte range"
        assert len(matches) == 1, "unexpected byte range response"
        start, end, total = map(int, matches[0])
        result = data.read_bytes()
        assert len(result) == end-start+1 <= cap
        if span.startswith("-"):
            assert end == total-1 and len(result) == int(span[1:])
        else:
            assert (start, end) == tuple(map(int, span.split("-")))
        return start, total, result


class Archive(io.RawIOBase):
    def __init__(self, shard):
        self.shard = shard
        offset, self.total, tail = request(shard, f"-{TAIL}", TAIL)
        self.windows = [(offset, tail)]
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (0 if whence == io.SEEK_SET else
                         self.position if whence == io.SEEK_CUR else self.total) + offset
        return self.position

    def read(self, size=-1):
        end = self.total if size == -1 else min(self.position + size, self.total)
        for start, payload in reversed(self.windows):
            if start <= self.position <= end <= start + len(payload):
                data = payload[self.position-start:end-start]
                self.position = end
                return data
        raise OSError(f"archive interval {self.position}:{end} was not prefetched")

    def prefetch(self, info):
        assert info.compress_size <= COMPRESSED_LIMIT and info.file_size <= DECOMPRESSED_LIMIT
        begin = info.header_offset
        end = min(begin + info.compress_size + 1024, self.total) - 1
        start, total, payload = request(self.shard, f"{begin}-{end}", COMPRESSED_LIMIT + 1024)
        assert total == self.total and start == begin
        self.windows.append((start, payload))


def plan(data, each):
    grouped = [[], [], []]
    for idx, row in enumerate(data):
        if any(len({loc[0] for ans in q["answers"] if (loc:=source(ans.get("source_url")))})>=2
               for q in row["questions"]):
            salt = f"KAM-AVERITEC-LINEAGE-DEC05:{idx}".encode()
            grouped[min(idx//1000, len(grouped)-1)].append((sha256(salt).hexdigest(), idx))
    return [sorted(rows)[:each] for rows in grouped]


def inputs():
    raw = INPUT.read_bytes()
    assert sha256(raw).hexdigest() == TRAIN_HASH
    assert raw == (ROOT/"raw"/"shared-task-train.json").read_bytes()
    data = json.loads(raw)
    assert len(data) == 3068
    return data


def grab(shard_index, rows):
    src = Archive(SHARDS[shard_index])
    result = []
    with zipfile.ZipFile(src) as z:
        prefix = "" if shard_index < 2 else "data_store/train/"
        members = {entry.filename for entry in z.infolist() if not entry.is_dir()}
        first, end = shard_index * 1000, (shard_index+1)*1000 if shard_index < 2 else 3068
        assert members == {f"{prefix}{idx}.json" for idx in range(first, end)}
        for _, idx in rows:
            member = z.getinfo(f"{prefix}{idx}.json")
            destination = CACHE / f"{idx}.json"
            if not destination.exists():
                src.prefetch(member)
                raw = z.read(member)
                src.windows.pop()
                with destination.open("xb") as f:
                    f.write(raw)
            else:
                raw = destination.read_bytes()
                assert len(raw) == member.file_size
                assert zipfile.crc32(raw) == member.CRC
            result.append(dict(index=idx, sha256=sha256(raw).hexdigest(),
                               bytes=len(raw), compressed_bytes=member.compress_size))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count_per_shard", type=int, choices=(1, 12))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draws = plan(inputs(), args.count_per_shard)
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as workers:
        payload = list(workers.map(lambda task:grab(*task), enumerate(draws)))
    with args.output.open("x") as f:
        json.dump(dict(release=RELEASE, train_hash=TRAIN_HASH, samples=payload), f, indent=2)
        f.write("\n")

"""Source-disjoint web confirmation built without loading predictions."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from prepare import KEY, TARGETS, WINDOW, digest, role, sha_file, source_host, token_keys
from readout import read, write
from bank import build


def run(earlier, predecessor, learned, out):
    tok = Tokenizer.from_file(str(earlier / "tokenizer.json"))
    tapes = [p for group in ("tape", "transfer_tape")
             for p in sorted((earlier / group).glob("*.npz"))]
    tapes += [predecessor/"fresh_tape"/"fresh.npz",predecessor/"temporal"/"fresh_tape"/"fresh.npz"]
    tapes += [learned/"fresh_tape"/"fresh.npz",learned/"temporal"/"fresh_tape"/"fresh.npz"]
    blocked_hosts = set()
    blocked_docs = set()
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        history = scratch / "prefix"
        with history.open("wb") as stream:
            for p in tapes:
                with np.load(p, allow_pickle=False) as d:
                    stream.write(d["tokens"].astype("<u2", copy=False).tobytes())
                    blocked_hosts.update(d["hosts"].tolist())
                    if "docs" in d:
                        blocked_docs.update(d["docs"].tolist())
        file = pq.ParquetFile(earlier / "corpus.parquet")
        collect = []
        seen_hosts = set(blocked_hosts)
        rng = np.random.default_rng(620323)
        scanned = 0
        for row_group in rng.permutation(file.num_row_groups):
            for batch in file.iter_batches(batch_size=512, row_groups=[int(row_group)],
                                           columns=("url", "dump", "text")):
                scanned += batch.num_rows
                data = batch.to_pydict()
                for url, dump, body in zip(data["url"], data["dump"], data["text"], strict=True):
                    if not (url and body and dump and len(body) > 1200):
                        continue
                    host = source_host(url)
                    key = digest(host).hex()
                    if not host or role(host) != "test" or key in seen_hosts:
                        continue
                    doc = digest(body)
                    if doc.hex() in blocked_docs:
                        continue
                    tokens = tok.encode(body, add_special_tokens=False).ids
                    if len(tokens) < WINDOW:
                        continue
                    begin = int.from_bytes(doc[8:], "little") % (len(tokens) - WINDOW + 1)
                    collect.append((key, dump, doc.hex(), np.asarray(tokens[begin:begin+WINDOW], dtype="<u2")))
                    seen_hosts.add(key)
                if len(collect) >= 640:
                    break
            if len(collect) >= 640:
                break
        candidates = {key for *_, row in collect for key in token_keys(row)}
        query, hits = scratch / "query", scratch / "hits"
        query.write_bytes(b"".join(sorted(candidates)))
        offsets, unique, overlaps = map(int, subprocess.run(
            [earlier / "exact_audit", query, history, hits], check=True,
            text=True, capture_output=True).stdout.split())
        assert unique == len(candidates)
        data = hits.read_bytes()
        assert len(data) == overlaps * 2 * KEY
        excluded = {data[i:i+2*KEY] for i in range(0, len(data), 2*KEY)}
        chosen = []
        for item in collect:
            keys = token_keys(item[-1])
            if excluded.isdisjoint(keys):
                chosen.append(item)
                excluded.update(keys)
            if len(chosen) == 512:
                break
        assert len(chosen) == 512, (scanned, len(collect), len(chosen))
    tape = out / "fresh_tape"
    tape.mkdir()
    path = tape / "fresh.npz"
    hosts, snapshots, docs, rows = zip(*chosen, strict=True)
    assert len(set(hosts)) == len(hosts) and set(hosts).isdisjoint(blocked_hosts)
    np.savez(path, tokens=np.stack(rows), hosts=hosts, snapshots=snapshots, docs=docs)
    write(tape / "receipt.json", dict(roles={"fresh": dict(sha256=sha_file(path),
        targets=len(rows)*TARGETS, groups=len(hosts), windows=len(rows))},
        tokenizer=sha_file(earlier/"tokenizer.json"), source_lock=sha_file(earlier/"SOURCE_LOCK.json"),
        earlier_tapes={str(p):sha_file(p) for p in tapes},
        scanned=scanned, candidate_prefixes=unique, earlier_offsets=offsets, overlap=overlaps))
    build(tape, out / "fresh_bank")


if __name__ == "__main__":
    run(*(Path(v).resolve() for v in sys.argv[1:]))

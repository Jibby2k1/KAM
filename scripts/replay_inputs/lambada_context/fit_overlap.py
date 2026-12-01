"""Count whole-paragraph overlaps against the exact registered fit corpora."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize


SALT = "kam-e164-lambada-complete-passage-v1"
FIT_MANIFEST = "ea2eccbca26d414dfdf47fc25c3f8a16ef3ec4437b345a3019c36ba9cfb3e251"


def words(text):
    return re.findall(r"\w+", normalize("NFKC", text).casefold())


def short(token):
    return sha256((SALT + "\0tok\0" + token).encode()).digest()[:8].hex()


def complete(tokens):
    return sha256((SALT + "\0paragraph\0" + " ".join(tokens)).encode()).hexdigest()


def make_lookup():
    from source import source_rows
    source = [words(text) for text in source_rows()]
    assert len(source) == 5153 and min(map(len, source)) >= 3
    return {"rows": len(source), "salt": SALT,
            "index": [[list(map(short, term[:3])), len(term), complete(term)] for term in source]}


def file_digest(path):
    sha = sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            sha.update(block)
    return sha.hexdigest()


def documents(path):
    with path.open("rb") as f:
        trailing = b""
        while chunk := f.read(1024 * 1024):
            parts = (trailing + chunk).split(b"\n\x00\n")
            trailing = parts.pop()
            yield from parts
        if trailing:
            yield trailing


def audit(corpus, lookup):
    assert set(lookup) == {"rows", "salt", "index"} and lookup["salt"] == SALT
    assert len(lookup["index"]) == lookup["rows"] == 5153
    manifest_path = corpus / "manifest.json"
    manifest_sha = file_digest(manifest_path)
    assert manifest_sha == FIT_MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    index = defaultdict(list)
    for row, (starts, width, target) in enumerate(lookup["index"]):
        index[tuple(starts)].append((row, width, target))
    cached = lru_cache(maxsize=65536)(short)
    found, reports = set(), {}
    for key in ("wiki-train", "code-train", "math-train"):
        path = corpus / f"{key}.bin"
        document_hash = file_digest(path)
        assert manifest["corpus"][key]["sha256"] == document_hash
        this, n = set(), 0
        for raw in documents(path):
            tokens = words(raw.decode("utf8"))
            keys = [cached(t) for t in tokens]
            for j, lookup_key in enumerate(zip(keys, keys[1:], keys[2:])):
                for i, width, signature in index.get(lookup_key, ()):
                    if i not in this and j + width <= len(tokens) and complete(tokens[j:j+width]) == signature:
                        this.add(i)
            n += 1
        found |= this
        reports[key] = {"documents": n, "sha256": document_hash,
                        "exact_normalized_contiguous_full_passage_hits": len(this)}
    return {"scope": "NFKC casefold Unicode word tokens; complete contiguous benchmark passage",
            "benchmark_rows": lookup["rows"], "all_domains_hit_rows": len(found),
            "fit_manifest_sha256": manifest_sha, "domains": reports, "raw_passage_transferred": False,
            "raw_fit_data_printed_or_transferred": False, "no_gpu_or_remote_write_needed": True}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--create-lookup", action="store_true")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--lookup", type=Path)
    options = parser.parse_args()
    if options.create_lookup:
        assert not options.corpus and not options.lookup
        print(json.dumps(make_lookup(), sort_keys=True, separators=(",", ":")))
    else:
        print(json.dumps(audit(options.corpus, json.loads(options.lookup.read_bytes())),
                         sort_keys=True))

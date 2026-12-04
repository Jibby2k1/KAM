"""Exact owner-local source and training exposure checks for frozen 2Wiki selection."""

from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
import unicodedata


CORPUS_PINS = {
    "wiki": "566ba276f0f92a3ff610b90ef2bcce35777107f45adf668d72980abd25c3a828",
    "code": "25c2b65ee0518fe17cb98d5cd06efd64c59e7882937caa5b9b5f24bfe89e01fc",
    "math": "a3c26da4d832e18928de53fe1a5c14735fe5d1633e975addc2a4d3cc49905572",
}
DOMAINS = tuple(CORPUS_PINS)
TEXT_POLICY = "NFKC casefold word sequences, full question or full displayed source body or title+body, within one training source document"
TOKEN_POLICY = "exact whole selected rendered gold/foil/null sentence, native standalone and explicit ASCII-space prefixes, within one issued train window including target word"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(text):
    """Match kam_math_kl_protocol.normalized exactly."""
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def displayed_text(row, titles):
    context = dict(row["context"])
    yield "question", row["question"]
    for role, title in zip(("earlier", "gold", "foil"), titles, strict=True):
        body = " ".join(context[title])
        yield role + "_body", body
        yield role + "_title_body", title + ". " + body


class ExactIndex:
    """Match entire patterns independently inside each registered record/window."""

    def __init__(self, items):
        self.by_size = defaultdict(lambda: defaultdict(list))
        for key, pattern in items:
            require(len(pattern) > 0, "empty exposure pattern")
            width = min(8, len(pattern))
            self.by_size[width][pattern[:width]].append((key, pattern))

    def match(self, sequence):
        hits = set()
        for width, prefixes in self.by_size.items():
            for start in range(len(sequence) - width + 1):
                for key, pattern in prefixes.get(sequence[start:start + width], ()):
                    if sequence[start:start + len(pattern)] == pattern:
                        hits.add(key)
        return hits


def corpus_documents(handle):
    """Stream the maintained newline-NUL-newline document encoding."""
    delimiter = b"\n\x00\n"
    pending = b""
    for block in iter(lambda: handle.read(1 << 20), b""):
        *complete, pending = (pending + block).split(delimiter)
        for document in complete:
            yield normalized(document.decode("utf-8"))
    yield normalized(pending.decode("utf-8"))


def exact_source_matches(corpus, rows):
    patterns, empty_by_role = [], defaultdict(int)
    for i, (row, titles, *_) in enumerate(rows):
        for role, text in displayed_text(row, titles):
            needle = normalized(text)
            if needle:
                patterns.append(((i, role), needle))
            else:
                empty_by_role[role] += 1
    index = ExactIndex(patterns)
    manifest = json.loads((corpus / "manifest.json").read_bytes())["corpus"]
    hits, coverage = set(), {}
    for domain, pin in CORPUS_PINS.items():
        name = f"{domain}-train"
        require(manifest[name]["sha256"] == pin, "original source archive authority differs")
        with (corpus / (name + ".bin")).open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == pin, "original source corpus bytes differ")
            stream.seek(0)
            nonempty = 0
            for document in corpus_documents(stream):
                if document:
                    nonempty += 1
                    hits.update((i, role, domain) for i, role in index.match(document))
        require(nonempty > 0, "original source archive has no documents")
        coverage[domain] = {"sha256": pin, "nonempty_documents": nonempty}
    details = {"corpora": coverage, "nonempty_pattern_count": len(patterns),
               "empty_pattern_count_by_field": dict(sorted(empty_by_role.items()))}
    return hits, details


def read_fit_windows(api, root, work, authority):
    import numpy as np

    admitted = json.loads(api.read_pinned(authority, api.AUTHORITY_SHA256))
    require((admitted["study"], admitted["archive_sha256"], admitted["training_sha256"],
             admitted["token_manifest_sha256"]) == (api.STUDY, api.ARCHIVE_SHA256, api.TRAINING_SHA256,
                                                     api.TOKEN_MANIFEST_SHA256)
            and set(admitted["fits"]) == set(map(str, api.SEEDS)), "wrong archived fit authority")
    api.read_pinned(work / "training.json", api.TRAINING_SHA256)
    token_manifest = json.loads(api.read_pinned(root / "token-manifest.json", api.TOKEN_MANIFEST_SHA256))
    model_fingerprints = (root / "model-sha256.txt").read_text()
    require((root / "model-origin.txt").read_text().splitlines() == [api.MODEL, api.REVISION],
            "original model identity changed")
    streams, stream_pins, plans, by_seed = [], {}, {}, {}
    for domain in api.DOMAINS:
        name = f"{domain}-train"
        stream = root / (name + ".u32")
        stream_pins[domain] = api.digest(stream)
        require(stream_pins[domain] == token_manifest[name]["sha256"], "original train token stream changed")
        streams.append(np.memmap(stream, mode="r", dtype="<u4"))
    for seed in api.SEEDS:
        refs = admitted["fits"][str(seed)]
        require(set(refs) == set(api.ARMS), "wrong matched fits")
        identities = []
        for arm in api.ARMS:
            ref = refs[arm]
            archived = json.loads(api.read_pinned(work / f"train-{seed}-{arm}.json", ref["training_receipt_sha256"]))
            fit = api.train_fit(archived, seed, arm)
            require({str(age): stamp for age, stamp in fit["checkpoints"].items()} == ref["checkpoints"]
                    and fit["identity"]["exposure_sha256"] == ref["exposure_sha256"]
                    and fit["identity"]["model_fingerprints"] == model_fingerprints, "archived fit lineage changed")
            identities.append({key: value for key, value in fit["identity"].items() if key != "arm"})
        require(identities[0] == identities[1], "fit pair lost shared schedule and initialization")
        plan = api.layout(streams, seed)
        digest = api.schedule_digest(plan)
        require(digest == identities[0]["exposure_sha256"], "consumed training schedule differs")
        require(tuple(array.shape for array in plan) == tuple((256, count) for count in api.BATCHES),
                "archived training schedule shape differs")
        plans[seed], by_seed[str(seed)] = plan, digest
    coverage = {"authority_sha256": api.AUTHORITY_SHA256, "training_sha256": api.TRAINING_SHA256,
                "archives_sha256": api.ARCHIVE_SHA256, "token_manifest_sha256": api.TOKEN_MANIFEST_SHA256,
                "stream_sha256": stream_pins, "schedule_sha256_by_fit": by_seed,
                "issued_windows": len(api.SEEDS) * 256 * sum(api.BATCHES), "words_per_window": api.WIDTH + 1}
    return streams, plans, api.WIDTH + 1, coverage


def exact_rendered_sentence_matches(tokenizer, matched, streams, plans, width, domains=DOMAINS):
    variants, covered, special = [], set(), set(tokenizer.all_special_ids)
    for index, payload in matched.items():
        for role, sentence in payload["visible"].items():
            require(bool(sentence.strip()), "unsupported empty rendered sentence boundary")
            unique = set()
            for prefix in ("", " "):
                words = tuple(tokenizer.encode(prefix + sentence, add_special_tokens=False))
                require(words and not special.intersection(words),
                        "unsupported special token in original rendered sentence")
                unique.add(words)
            for words in sorted(unique):
                variants.append(((index, role), words))
            covered.add((index, role))

    indexer = ExactIndex(variants)
    hits, n_windows = set(), 0
    for seed, plan in plans.items():
        for domain, stream, offsets in zip(domains, streams, plan, strict=True):
            for start in offsets.ravel():
                window = tuple(map(int, stream[start:start + width]))
                require(len(window) == width, "issued training window exceeds its pinned corpus stream")
                hits.update((i, role, seed, domain) for i, role in indexer.match(window))
                n_windows += 1
    return hits, {"row_role_coverage": len(covered), "unique_variants_per_row_role_summed": len(variants),
                  "issued_windows_scanned": n_windows}

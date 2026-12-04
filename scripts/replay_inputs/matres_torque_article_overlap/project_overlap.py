"""Project only cached TORQUE article IDs and count matches to pinned Platinum filenames."""

import argparse
from collections import defaultdict
from hashlib import sha1, sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat


HERE = Path(__file__).resolve().parent
E399 = HERE.parent / "torque_set_admission"
PROTOCOL_SHA256 = "5b8e0a3c562611c96152c78598a376d58b14c56cf9b6dc8fddc8f492307a2fef"
COMMIT_SHA1 = "d6518a5a79d940d749c95ee5b72830714b132238"
COMMIT_METADATA_BYTES = 1343
COMMIT_METADATA_SHA256 = "7a764dc6f5414fef73ee2031d2615947f78a0aaa1e2f98d20eb4e9a97e6006e7"
TREE_SHA1 = "a1b011707a85b39599a90f685c3265f8cd52bb66"
TREE_METADATA_SHA256 = "a2a5c0347d5028ffba301ff54a0b8234158925fe0413d2a69668bb47594693a6"
TREE_METADATA_BYTES = 2_272_765
TREE_ENTRIES = 6352
EVALUATION = "data/TempEval3/Evaluation/"
ORIGINAL = EVALUATION + "te3-platinum"
NORMALIZED = EVALUATION + "te3-platinum-normalized"
ALTERNATE = EVALUATION + "TE3-platinum-test"
SUBTREES = {ORIGINAL: "fdf1ce7d0f7717ff5636e0091ee392b61cf7bfc4",
            NORMALIZED: "23fbfe28df85ff7042ef1cb09fc2f101590a3d6a",
            ALTERNATE: "f22e035137750afbafff09c520ce8989c3f2447f"}
TORQUE_BYTES = 2_250_044
TORQUE_SHA256 = "7a8dd84c984f28a5284bdfda57b447218e1269cd2eaf05b5e173394fc1522434"
TORQUE_BLOB_SHA1 = "d7ac85423dd40df7c5bfeb637f801a275746858b"
E399_RECEIPT_SHA256 = "57b188e7a0c4d83e7435b5860757d401b4eae806c3c1882fc0d0955e7561269b"
E399_LOCK_SHA256 = "bd1c531d155150545fb8ec6249e8bf81cc9820f315ca456a4ae841258ee60a36"
PASSAGES = 145
ARTICLE_ROOTS = 79
PLATINUM_ARTICLES = 20
CLEAN_ARTICLE_FLOOR = 8
ALIAS = {"nyt_20130321_sarkozy": "nyt_20130321_sarcozy"}
NAME = re.compile(r"[A-Za-z0-9.-]+(?:_[A-Za-z0-9.-]+)*\Z")
NUMBER = re.compile(r"[0-9]+\Z")
HEX = re.compile(r"[a-f0-9]{40}\Z")
SPACE = re.compile(rb"[ \r\n\t]*")
TOKEN = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"|[{}\[\],:]|true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')


class Stop(ValueError):
    """Fail with a public-safe diagnosis and no source strings."""


def require(condition, note):
    if not condition:
        raise Stop(note)


def git_sha(kind, payload):
    return sha1(kind + b" " + str(len(payload)).encode("ascii") + b"\0" + payload).hexdigest()


def pinned(path, digest, size=None):
    if size is not None:
        require(path.stat().st_size == size, "Artifact byte count differs from its pin")
    payload = path.read_bytes()
    require((size is None or len(payload) == size) and sha256(payload).hexdigest() == digest,
            "Artifact SHA-256 differs from its pin")
    return payload


class Framing:
    """Consume strict JSON framing without decoding skipped strings."""

    def __init__(self, raw):
        self.raw = raw
        self.offset = 0

    def next(self):
        offset = SPACE.match(self.raw, self.offset).end()
        if offset == len(self.raw):
            self.offset = offset
            return b""
        token = TOKEN.match(self.raw, offset)
        require(token is not None, "Unexpected JSON token in cached frame")
        self.offset = token.end()
        return token.group()

    def is_next(self, expected):
        start = self.offset
        token = self.next()
        self.offset = start
        return token == expected

    def expect(self, expected):
        require(self.next() == expected, "Unexpected delimiter in cached JSON frame")

    def keys(self, *, opened=False):
        if not opened:
            self.expect(b"{")
        if self.is_next(b"}"):
            self.next()
            return
        while True:
            key = self.next()
            require(key.startswith(b'"'), "Expected an object key in cached JSON frame")
            self.expect(b":")
            yield key
            delimiter = self.next()
            if delimiter == b"}":
                return
            require(delimiter == b",", "Unexpected object entry delimiter")

    def skip(self):
        value = self.next()
        if value == b"{":
            for _ in self.keys(opened=True):
                self.skip()
        elif value == b"[":
            if self.is_next(b"]"):
                self.next()
                return
            while True:
                self.skip()
                delimiter = self.next()
                if delimiter == b"]":
                    return
                require(delimiter == b",", "Unexpected array entry delimiter")
        else:
            require(value and value not in (b"}", b"]", b",", b":"), "Missing JSON scalar")


def read_id(frame):
    value = None
    for key in frame.keys():
        if key != b'"passageID"':
            frame.skip()
            continue
        require(value is None, "Duplicate events.passageID field")
        raw = frame.next()
        require(raw.startswith(b'"'), "events.passageID is not a string")
        value = json.loads(raw)
        require(isinstance(value, str) and bool(value), "events.passageID is empty")
    require(value is not None, "Missing events.passageID field")
    return value


def passage_ids(raw):
    frame = Framing(raw)
    keys, passages = set(), set()
    for key in frame.keys():
        require(key != b'""' and key not in keys, "Missing or duplicate top-level passage key")
        keys.add(key)
        identity = None
        for field in frame.keys():
            if field == b'"events"':
                require(identity is None, "Duplicate events object in cached passage")
                identity = read_id(frame)
            else:
                frame.skip()
        require(identity is not None and identity not in passages, "Missing or duplicate publisher passage identity")
        passages.add(identity)
    frame.expect(b"")
    return passages


def canonical(name):
    require(NAME.fullmatch(name) is not None and name not in (".", ".."), "Unsafe article spelling")
    lower = name.lower()
    return ALIAS.get(lower, lower)


def torque_articles(passages, expected_passages=PASSAGES, expected_roots=ARTICLE_ROOTS):
    require(len(passages) == expected_passages, "TORQUE passage count differs from E399")
    by_root = {}
    for identity in passages:
        root, separator, segment = identity.rpartition("_sentid_")
        require(bool(separator) and NUMBER.fullmatch(segment) is not None and NAME.fullmatch(root) is not None,
                "TORQUE passage ID differs from the registered E399 naming grammar")
        collection, delimiter, doc = root.partition("_")
        require(bool(collection) and bool(delimiter) and bool(doc), "TORQUE source has no registered collection prefix")
        by_root[root] = canonical(doc)
    require(len(by_root) == expected_roots, "TORQUE article count differs from E399")
    require(len(set(by_root.values())) == len(by_root), "Distinct TORQUE article roots collide after normalization")
    return set(by_root.values())


def verify_tree(payload, expected_sha, *, reported_sha=None):
    root = json.loads(payload)
    require(root["sha"] == (expected_sha if reported_sha is None else reported_sha) and root["truncated"] is False,
            "Unexpected metadata reference or truncated Git tree")
    entries, children = {}, defaultdict(list)
    modes = {"040000": "tree", "100644": "blob", "100755": "blob", "120000": "blob", "160000": "commit"}
    for row in root["tree"]:
        path, mode, kind, digest = (row[key] for key in ("path", "mode", "type", "sha"))
        require(path not in entries and all(part and part not in (".", "..") and "\0" not in part for part in path.split("/")) and
                modes.get(mode) == kind and HEX.fullmatch(digest) is not None, "Invalid or duplicate public tree entry")
        entries[path] = (kind, digest)
        parent, _, name = path.rpartition("/")
        name = name.encode("utf-8")
        # Git orders tree names as if a trailing slash follows their name.
        key = name + b"/" if kind == "tree" else name
        children[parent].append((key, mode.lstrip("0").encode("ascii") + b" " + name + b"\0" + bytes.fromhex(digest)))
    directories = {name: digest for name, (kind, digest) in entries.items() if kind == "tree"}
    directories[""] = expected_sha
    require(set(children) <= directories.keys(), "Public Git metadata omits a parent directory")
    for directory, digest in directories.items():
        content = b"".join(data for _, data in sorted(children[directory]))
        require(git_sha(b"tree", content) == digest, "Reconstructed Git tree identity differs from metadata")
    return entries


def direct_stems(entries, directory, suffix):
    return {PurePosixPath(path).name.removesuffix(suffix) for path, (kind, _) in entries.items()
            if kind == "blob" and str(PurePosixPath(path).parent) == directory and path.endswith(suffix)}


def platinum_stems(entries):
    require(all(entries.get(directory) == ("tree", digest) for directory, digest in SUBTREES.items()),
            "Pinned Platinum subtree identities differ")
    original = direct_stems(entries, ORIGINAL, ".tml")
    normalized = direct_stems(entries, NORMALIZED, ".tml")
    alternate = direct_stems(entries, ALTERNATE, ".tml.TE3input")
    require(len(original) == len(normalized) == len(alternate) == PLATINUM_ARTICLES and original == normalized,
            "Expected 20 identical original and normalized document stems")
    require(original - alternate == {"nyt_20130321_sarcozy"} and alternate - original == set(ALIAS),
            "Alternate Platinum filename roster differs beyond the documented alias")
    names = set(map(canonical, original))
    require(len(names) == PLATINUM_ARTICLES and names == set(map(canonical, alternate)),
            "Platinum filenames collide or disagree after the documented alias")
    return names


def verified_e399():
    safe = json.loads(pinned(E399 / "source.safe.json", E399_RECEIPT_SHA256))
    lock = json.loads(pinned(E399 / "source-v1" / "SOURCE_LOCK_E399.json", E399_LOCK_SHA256))
    authority = lock["authority"]["dev"]
    require((safe["source_bytes"], safe["source_sha256"], safe["source_git_blob_sha1"], safe["source_lock_sha256"]) ==
            (TORQUE_BYTES, TORQUE_SHA256, TORQUE_BLOB_SHA1, E399_LOCK_SHA256) and
            (authority["bytes"], authority["git_blob_sha1"], authority["path"]) ==
            (TORQUE_BYTES, TORQUE_BLOB_SHA1, "data/dev.json") and
            lock["commit"] == "ab27019cc6a317fde3c879900499f02acce8b16d" and
            (safe["census"]["passages"], safe["census"]["article_components"]) == (PASSAGES, ARTICLE_ROOTS),
            "E399 source pins or published census disagree")


def assessment(torque, platinum):
    matched = len(torque & platinum)
    ceiling = len(platinum) - matched
    return {
        "matched_platinum_articles": matched,
        "upper_bound_platinum_articles_after_identity_reservation": ceiling,
        "required_clean_articles": CLEAN_ARTICLE_FLOOR,
        "source_decision": "close_below_eight_clean_articles" if ceiling < CLEAN_ARTICLE_FLOOR else "requires_separate_case_and_text_qualification",
    }


def run(metadata, commit_metadata, cache):
    pinned(HERE / "PROTOCOL.md", PROTOCOL_SHA256)
    verified_e399()
    commit = json.loads(pinned(commit_metadata, COMMIT_METADATA_SHA256, COMMIT_METADATA_BYTES))
    require((commit["sha"], commit["tree"]["sha"]) == (COMMIT_SHA1, TREE_SHA1), "Platinum commit-to-tree pin differs")
    pub = pinned(metadata, TREE_METADATA_SHA256, TREE_METADATA_BYTES)
    entries = verify_tree(pub, TREE_SHA1, reported_sha=COMMIT_SHA1)
    require(len(entries) == TREE_ENTRIES, "Recursive Git tree entry count differs")
    platinum = platinum_stems(entries)
    require(stat.S_IMODE(cache.stat().st_mode) == 0o600 and not cache.is_symlink(), "Expected owner-local authenticated cache")
    raw = pinned(cache, TORQUE_SHA256, TORQUE_BYTES)
    require(git_sha(b"blob", raw) == TORQUE_BLOB_SHA1, "TORQUE public Git blob identity differs")
    torque = torque_articles(passage_ids(raw))
    return {
        "study": "kam-matres-platinum-torque-article-overlap-v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "platinum_commit_sha1": COMMIT_SHA1,
        "platinum_commit_metadata_sha256": COMMIT_METADATA_SHA256,
        "platinum_tree_sha1": TREE_SHA1,
        "platinum_metadata_sha256": TREE_METADATA_SHA256,
        "platinum_metadata_bytes": TREE_METADATA_BYTES,
        "git_tree_reconstructed": True,
        "torque_e399_receipt_sha256": E399_RECEIPT_SHA256,
        "torque_source_sha256": TORQUE_SHA256,
        "torque_blob_sha1": TORQUE_BLOB_SHA1,
        "torque_source_bytes": TORQUE_BYTES,
        "torque_registered_passages": PASSAGES,
        "torque_article_roots": len(torque),
        "platinum_article_stems": len(platinum),
        "platinum_cases_or_labels_accessed": False,
        "torque_case_text_or_labels_decoded": False,
        **assessment(torque, platinum),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "commit-metadata", "torque-cache", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    try:
        output = (json.dumps(run(args.metadata, args.commit_metadata, args.torque_cache), sort_keys=True, indent=2) + "\n").encode()
        fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(output)
    except Stop as exc:
        parser.exit(1, f"Identity projection stopped: {exc}\n")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        parser.exit(1, "Identity projection stopped on malformed or unavailable source.\n")
    print("Article overlap aggregate SHA-256", sha256(output).hexdigest())


if __name__ == "__main__":
    main()

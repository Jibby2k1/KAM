"""Build or check the NCG allowance from official Git metadata, without blob reads."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha1, sha256
import json
from pathlib import Path
import re


REVISION = "b328a4992af4059a97ecd0bb9f27ad1aee06014d"
TREE = "0655044c03fa79c6ee0f4390aa1c715f0cdb0501"
GITHUB = "https://api.github.com/repos/ncg-task/training-data"
SHA1 = re.compile("[0-9a-f]{40}")
ARXIV = re.compile(r"(\d{4}\.\d{4,5})(?:v[1-9]\d*)?")
ACL = re.compile(r"(?:[A-Z]\d{2}-\d{4}|\d{4}\.[a-z0-9][a-z0-9_-]*\.\d+)")
SAFE_PATH = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
EXPECTED = {
    "native_stanza": (237, 6_180_775),
    "sentences": (237, 17_996),
    "entities": (237, 724_386),
    "info_units": (1_050, 2_057_778),
    "triples": (1_050, 837_901),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate metadata key")
    return obj


def read_metadata(path, byte_limit):
    with path.open("rb") as stream:
        data = stream.read(byte_limit + 1)
    require(len(data) <= byte_limit, "metadata byte cap exceeded")
    return json.loads(data, object_pairs_hook=unique_object)


def git_oid(kind, data):
    header = f"{kind} {len(data)}\0".encode("ascii")
    return sha1(header + data, usedforsecurity=False).hexdigest()


def verified_entries(commit, tree):
    require(commit["sha"] == REVISION and commit["tree"]["sha"] == TREE, "wrong commit or root tree")
    require(tree["sha"] == TREE and tree["truncated"] is False, "wrong or partial tree")
    require(len(tree["tree"]) == 4_021, "unexpected tree size")
    entries = {}
    children = defaultdict(list)
    for row in tree["tree"]:
        path = row["path"]
        pieces = path.split("/")
        require(not any(part in ("", ".", "..") for part in pieces), "unsafe metadata path")
        require(path not in entries and SHA1.fullmatch(row["sha"]), "duplicate path or malformed Git ID")
        kind, mode = row["type"], row["mode"]
        require((kind, mode) in {("tree", "040000"), ("blob", "100644"), ("blob", "100755")},
                "unsupported Git entry")
        if kind == "blob":
            require(type(row["size"]) is int and row["size"] > 0, "invalid file size")
        entries[path] = row
        parent, _, name = path.rpartition("/")
        encoded = name.encode("utf-8")
        sort_name = encoded + (b"/" if kind == "tree" else b"")
        git_mode = mode.lstrip("0").encode("ascii")
        children[parent].append((sort_name, git_mode + b" " + encoded + b"\0" + bytes.fromhex(row["sha"])))
    for parent, rows in children.items():
        require(not parent or parent in entries and entries[parent]["type"] == "tree", "orphan directory")
        expected = entries[parent]["sha"] if parent else TREE
        require(git_oid("tree", b"".join(record for _, record in sorted(rows))) == expected, "tree hash mismatch")
    require(set(children) == {""} | {p for p, r in entries.items() if r["type"] == "tree"}, "incomplete tree")
    return entries


def identity(stem):
    arxiv = ARXIV.fullmatch(stem)
    if arxiv:
        return "arxiv", arxiv.group(1)
    require(ACL.fullmatch(stem), "unrecognized paper basename syntax")
    return "acl_anthology", stem


def payload_type(parts):
    if len(parts) == 3:
        if parts[-1].endswith("-Stanza-out.txt"):
            return "native_stanza"
        return {"sentences.txt": "sentences", "entities.txt": "entities"}.get(parts[-1])
    if len(parts) == 4:
        folder, name = parts[2:]
        if folder == "info-units" and name.endswith(".json"):
            return "info_units"
        if folder == "triples" and name.endswith(".txt"):
            return "triples"
    return None


def manifests(entries):
    papers = {}
    totals = Counter()
    unit_files = defaultdict(lambda: defaultdict(set))
    payloads = []
    for path, row in sorted(entries.items()):
        if row["type"] != "blob":
            continue
        parts = path.split("/")
        if len(parts) == 3 and parts[-1].endswith(".pdf"):
            directory = "/".join(parts[:2])
            require(directory not in papers and SAFE_PATH.fullmatch(directory), "duplicate or unsafe paper directory")
            stem = parts[-1][:-4]
            papers[directory] = (stem, *identity(stem))
        kind = payload_type(parts)
        if kind is None:
            continue
        require(SAFE_PATH.fullmatch(path) and row["mode"] == "100644", "unsafe release entry")
        directory = "/".join(parts[:2])
        name = parts[-1]
        unit_files[directory][kind].add(name)
        totals[kind] += row["size"]
        payloads.append((path, kind, row["mode"], row["size"], row["sha"]))

    require(len(papers) == 237 and set(papers) == set(unit_files), "wrong paper coverage")
    require(len({paper[1:] for paper in papers.values()}) == 237, "duplicate typed filename identity")
    require(Counter(p[1] for p in papers.values()) == {"arxiv": 181, "acl_anthology": 56}, "wrong paper ID shape")
    require({kind: (sum(p[1] == kind for p in payloads), totals[kind]) for kind in EXPECTED} == EXPECTED,
            "allowlist totals mismatch")
    for directory, members in unit_files.items():
        require(set(members) == set(EXPECTED), "incomplete per-paper inventory")
        require(members["native_stanza"] == {papers[directory][0] + "-Stanza-out.txt"}, "paper basename mismatch")
        require(members["sentences"] == {"sentences.txt"} and members["entities"] == {"entities.txt"},
                "missing annotation file")
        require({p[:-5] for p in members["info_units"]} == {p[:-4] for p in members["triples"]},
                "missing matching unit name")

    paths = "path\tkind\tgit_mode\tbytes\tgit_blob_sha1\n" + "".join(
        "\t".join(map(str, row)) + "\n" for row in payloads
    )
    paper_refs = "directory\tfilename_stem\tidentity_hint_type\tidentity_hint\n" + "".join(
        "\t".join((directory, *row)) + "\n" for directory, row in sorted(papers.items())
    )
    readme = entries["README.md"]
    return (
        paths.encode("ascii"),
        paper_refs.encode("ascii"),
        {"bytes": readme["size"], "git_blob_sha1": readme["sha"]},
    )


def files(commit, tree):
    paths, papers, readme = manifests(verified_entries(commit, tree))
    lock = {
        "study": "kam-ncg-publisher-train-source-only-v1",
        "publisher": "ncg-task/training-data",
        "source_role": "publisher_train_only",
        "git_commit": REVISION,
        "git_root_tree_sha1": TREE,
        "tree_entries_metadata_only": 4_021,
        "metadata_urls": {
            "commit": f"{GITHUB}/git/commits/{REVISION}",
            "tree": f"{GITHUB}/git/trees/{TREE}?recursive=1",
        },
        "raw_base_for_allowlisted_paths_only": f"https://raw.githubusercontent.com/ncg-task/training-data/{REVISION}/",
        "author_readme_metadata": readme,
        "paper_directories": 237,
        "paper_basename_id_syntax_counts": {"acl_anthology": 56, "arxiv": 181},
        "paper_id_crosswalk_resolved_in_this_lock": False,
        "allowlist": {
            "filename": "TRAIN_PAYLOADS.tsv",
            "sha256": sha256(paths).hexdigest(),
            "files": sum(count for count, _ in EXPECTED.values()),
            "bytes": sum(size for _, size in EXPECTED.values()),
            "counts_by_kind": {
                kind: {"files": count, "bytes": size} for kind, (count, size) in EXPECTED.items()
            },
        },
        "paper_refs_metadata_only": {"filename": "TRAIN_PAPERS.tsv", "sha256": sha256(papers).hexdigest()},
        "corpus_payload_ever_read_by_builder": False,
        "license_scope": "author task site advertises CC BY-SA 4.0; underlying text scope remains to qualify",
    }
    lock_bytes = (json.dumps(lock, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return {"TRAIN_PAYLOADS.tsv": paths, "TRAIN_PAPERS.tsv": papers, "SOURCE_LOCK.json": lock_bytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit-metadata", type=Path, required=True)
    parser.add_argument("--tree-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, data in files(
        read_metadata(args.commit_metadata, 131_072),
        read_metadata(args.tree_metadata, 3_000_000),
    ).items():
        path = args.output_dir / name
        if args.check:
            require(path.read_bytes() == data, "saved metadata lock differs")
        else:
            with path.open("xb") as stream:
                stream.write(data)
        print(f"{sha256(data).hexdigest()}  {name}")


if __name__ == "__main__":
    main()

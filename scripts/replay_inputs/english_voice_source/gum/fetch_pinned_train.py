"""Lock the publisher roster before fetching any GUM syntax object."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request

LOCK = "7be53a8d287336930e3d383070d3628819640b3910f9fa2e79a58f8d81934db2"
NAME = re.compile(r"(?<![A-Za-z0-9_])GUM_([a-z]+)_([A-Za-z0-9_\-]+)")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def specification():
    raw = Path(__file__).with_name("protocol.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK:
        raise ValueError("source protocol hash mismatch")
    return json.loads(raw)


def get(url, max_bytes):
    request = urllib.request.Request(url, headers={"User-Agent": "KAM-source-only-census"})
    with urllib.request.urlopen(request, timeout=15) as response:
        data = response.read(max_bytes)
    if len(data) >= max_bytes:
        raise ValueError("public source object exceeded declared byte bound")
    return data


def roster(source):
    revision = source["revision"]
    repo = source["repository"]
    raw = f"https://raw.githubusercontent.com/{repo}/{revision}/"
    split = get(raw + source["split_manifest"], source["split_manifest_bytes"] + 1)
    license_text = get(raw + "LICENSE.md", 10000)
    if (len(split) != source["split_manifest_bytes"] or git_blob(split) != source["split_manifest_git_blob"]
            or git_blob(license_text) != source["annotation_license_git_blob"]):
        raise ValueError("public split or license metadata pin mismatch")
    held, training = split.decode().split("\n## train\n", 1)
    train = {m.group(0): m.group(1) for m in NAME.finditer(training)}
    held = {m.group(0) for m in NAME.finditer(held)}
    if len(train) != source["publisher_train_docs"] or train.keys() & held:
        raise ValueError("changed publisher training or held-out role separation")
    selected = {doc: genre for doc, genre in train.items() if genre in source["allowed_genres"]}
    if (len(selected) != source["selected_docs"] or
            Counter(selected.values()) != source["allowed_genres"]):
        raise ValueError("changed allowlisted genre counts")
    api = f"https://api.github.com/repos/{repo}/git"
    commit = json.loads(get(f"{api}/commits/{revision}", 32768))
    if commit["sha"] != revision:
        raise ValueError("repository release commit mismatch")
    tree_sha = commit["tree"]["sha"]
    tree = json.loads(get(f"{api}/trees/{tree_sha}?recursive=1", 3500000))
    if tree["truncated"] or tree["sha"] != tree_sha:
        raise ValueError("incomplete or mismatched repository tree metadata")
    inventory = {entry["path"]: entry for entry in tree["tree"] if entry["type"] == "blob"}
    rows = []
    for doc, genre in sorted(selected.items()):
        path = f"dep/{doc}.conllu"
        entry = inventory[path]
        rows.append({"path": path, "genre": genre, "bytes": entry["size"], "git_blob": entry["sha"]})
    bounds(source, rows)
    rows_as_arrays = [[row[k] for k in ("path", "bytes", "git_blob", "genre")] for row in rows]
    if hashlib.sha256(canonical(rows_as_arrays)).hexdigest() != source["exact_ordered_path_size_blob_genre_manifest_sha256"]:
        raise ValueError("public dependency member inventory changed")
    if set(source["excluded_prior_erst_genres"]) & set(selected.values()):
        raise ValueError("training roster intersects earlier eRST genres")
    return {"protocol_sha256": LOCK, "publisher_train_documents": len(train), "held_out_overlap": 0, "entries": rows}


def bounds(source, rows):
    if len(rows) != source["selected_docs"] or Counter(row["genre"] for row in rows) != source["allowed_genres"]:
        raise ValueError("private roster counts disagree with source lock")
    expected = source["native_payload_bytes"]
    if sum(row["bytes"] for row in rows) != expected or expected + len(rows) >= source["native_payload_read_cap_bytes"]:
        raise ValueError("private roster byte bound failed")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError("repeated document objects")
    for row in rows:
        if re.fullmatch(r"dep/GUM_" + re.escape(row["genre"]) + r"_[A-Za-z0-9_\-]+\.conllu", row["path"]) is None:
            raise ValueError("attempted fetch outside native train allowlist")


def read_roster(source, path):
    raw = path.read_bytes()
    identity = hashlib.sha256(raw).hexdigest()
    committed = path.parent.joinpath("metadata-lock.sha256").read_text().strip()
    if identity != committed:
        raise ValueError("private metadata roster commitment changed")
    manifest = json.loads(raw)
    if manifest["protocol_sha256"] != LOCK or manifest["held_out_overlap"] != 0:
        raise ValueError("private metadata roster does not establish protected phases")
    bounds(source, manifest["entries"])
    return manifest, identity


def download(source, private, manifest):
    base = f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/"
    out = private / "conllu"
    out.mkdir(mode=0o700, exist_ok=True)

    def fetch(row):
        dest = out / Path(row["path"]).name
        if dest.exists():
            existing = dest.read_bytes()
            if len(existing) != row["bytes"] or git_blob(existing) != row["git_blob"]:
                raise ValueError("a previous artifact does not match source lock")
            return 0
        data = get(base + row["path"], row["bytes"] + 1)
        if len(data) != row["bytes"] or git_blob(data) != row["git_blob"]:
            raise ValueError("native annotation object size or Git blob mismatch")
        with dest.open("xb") as stream:
            stream.write(data)
        dest.chmod(0o600)
        return len(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return sum(pool.map(fetch, manifest["entries"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("lock", "fetch"))
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    config = specification()
    source = config["source"]
    args.private.mkdir(mode=0o700, exist_ok=True)
    target = args.private / "roster.json"
    if args.phase == "lock":
        seal = canonical(roster(source)) + b"\n"
        with target.open("xb") as out:
            out.write(seal)
        target.chmod(0o600)
        digest = hashlib.sha256(seal).hexdigest()
        with args.private.joinpath("metadata-lock.sha256").open("x") as out:
            out.write(digest + "\n")
        print("Metadata-only private training roster SHA-256", digest)
    else:
        manifest, identity = read_roster(source, target)
        transferred = download(source, args.private, manifest)
        print(f"Verified {len(manifest['entries'])} immutable training objects. New payload: {transferred} bytes. Roster SHA-256: {identity}")


if __name__ == "__main__":
    main()

"""Verify corpus bytes and only export exact document overlap counts."""

from argparse import ArgumentParser
from hashlib import sha256
import itertools
import json
from pathlib import Path
from unicodedata import normalize

FILES = {
    "train": ("TinyStoriesV2-GPT4-train.128MiB.txt", 134217728,
              "7fdce72ef72919e8db78cc2580e100b4d0d17702fd70b261978480e8bad1a618"),
    "validation": ("TinyStories-valid.validation.txt", 11251300,
                   "cd86432a3efbee3d7bc32902641ce3272830f696ddc12e15514d1f7800b23603"),
    "test": ("TinyStories-valid.test.txt", 11251301,
             "2ea11a0939f6e0a536e317e91aac293035886d138a0879ea4f38ee3396e32671"),
}
MARK = b"<|endoftext|>"


def profile(raw):
    pieces = raw.split(MARK)
    identities = set()
    count = size = 0
    # Only spans bounded by two publisher markers have a verified start and end.
    for span in pieces[1:-1]:
        text = " ".join(normalize("NFC", span.decode("utf-8")).casefold().split())
        if text:
            identities.add(sha256(text.encode()).digest())
            size += len(span)
            count += 1
    return identities, {"delimiters": len(pieces)-1, "complete_story_spans": count,
                        "complete_span_bytes": size, "unique_normalized_stories": len(identities)}


def main(root, out):
    roles, summaries = {}, {}
    for role, (name, count, digest) in FILES.items():
        raw = (root / name).read_bytes()
        if len(raw) != count or sha256(raw).hexdigest() != digest:
            raise ValueError(f"Historical byte authority changed for {role}")
        roles[role], summaries[role] = profile(raw)
    overlaps = {left+"__"+right: len(roles[left] & roles[right])
                for left,right in itertools.combinations(roles,2)}
    result = {"study": "kam-tinystories-pretraining-exact-source-census-v1",
              "archives": {key: list(value[1:]) for key,value in FILES.items()},
              "roles": summaries, "exact_normalized_story_intersections": overlaps,
              "novel_validation_vs_train": len(roles["validation"]-roles["train"]),
              "novel_test_vs_train_and_validation": len(roles["test"]-roles["train"]-roles["validation"]),
              "normalization": "NFC, case-fold, collapse whitespace", "raw_stories_exported": False}
    data = (json.dumps(result,sort_keys=True,separators=(",",":"))+"\n").encode()
    with out.open("xb") as f:
        f.write(data)
    print(sha256(data).hexdigest(),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.root,args.output)

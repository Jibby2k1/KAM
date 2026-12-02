"""Private title-only projection from authenticated pre-existing prepared Wiki archives."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize


MANIFEST="e31886416ca479b42de9ccd30ee34d30037c2045ddde3aa2d192149badf9cd90"
COUNTS={"train":3830,"validation":32,"test":26}
HEAD=re.compile(r"^\s*=\s+([^=].*?)\s+=\s*$")


def fold(s):
    return " ".join(normalize("NFKC",s.replace("_"," ")).casefold().split())


def write(p,d):
    raw=(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    with p.open("xb") as out:
        out.write(raw)
    p.chmod(0o600)
    return sha256(raw).hexdigest()


def main(a):
    b=(a.anchor/"token-manifest.json").read_bytes()
    if sha256(b).hexdigest()!=MANIFEST:
        raise ValueError("Wrong complete original source archive registry")
    entries=json.loads(b)
    titles={}
    verified={}
    for split,expected in COUNTS.items():
        tag="wiki-"+split
        path=a.anchor/"corpus"/(tag+".bin")
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=entries[tag]["source_sha256"]:
            raise ValueError("Unexpected original source archive body pin")
        docs=[d for d in raw.decode().split("\n\x00\n") if d.strip()]
        found=[]
        for doc in docs:
            match=next((m for line in doc.splitlines() if (m:=HEAD.fullmatch(line))),None)
            if not match:
                raise ValueError("Original prepared source doc lost exact title")
            found.append(fold(match.group(1)))
        if len(found)!=expected:
            raise ValueError("Original Wiki archive title denominator differs")
        titles[split]=found
        verified[tag]=entries[tag]["source_sha256"]
    a.output.mkdir(mode=0o700)
    private=write(a.output/"private-title-projection.json",titles)
    summary=write(a.output/"archive-title-receipt.json",{
        "original_anchor_manifest_sha256":MANIFEST,"verified_original_document_source_sha256":verified,
        "original_wiki_document_counts":COUNTS,"private_projection_sha256":private,
        "distinct_folded_titles":len({x for vals in titles.values() for x in vals}),
        "emitted_no_archive_text_or_source_outcomes":True})
    print("E176-anchored prior article footprint receipt SHA-256",summary)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--anchor",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    main(p.parse_args())

"""Count exact normalized DROP question and complete-passage hits in the registered fit streams."""
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def words(x):
    return tuple(re.findall(r"\w+",normalize("NFKC",x).casefold()))


def documents(path, chunk=1<<20):
    delim=b"\n\x00\n"
    pending=b""
    with path.open("rb") as f:
        while block:=f.read(chunk):
            records=(pending+block).split(delim)
            pending=records.pop()
            yield from records
    if pending:
        yield pending


def main(fit,stage):
    manifest_path=fit/"manifest.json"
    manifest=json.loads(manifest_path.read_bytes())
    prep_path=stage/"source-seal.json"
    prep=json.loads(prep_path.read_bytes())
    lookup=defaultdict(list)
    expected={}
    for phase in ("timing","benchmark"):
        p=stage/f"{phase}-prompts.json"
        assert sha(p)==prep["panels"][phase]["sha256"]
        rows=json.loads(p.read_bytes())
        expected[phase]=len(rows)
        for row in rows:
            for key in ("question","passage"):
                full=words(row[key])
                assert len(full)>=3
                width=3
                lookup[full[:width]].append((phase,key,row["id"],full))
    sources={}
    for label in ("wiki","code","math"):
        tag=f"{label}-train"
        source=fit/(tag+".bin")
        pin=sha(source)
        assert pin==manifest["corpus"][tag]["sha256"]
        counts={(p,k):set() for p in expected for k in ("question","passage")}
        docs=0
        for doc in documents(source):
            text=words(doc.decode("utf-8"))
            for j in range(len(text)-2):
                if match:=lookup.get(text[j:j+3]):
                    for phase,key,opaque,phrase in match:
                        if text[j:j+len(phrase)]==phrase:
                            counts[phase,key].add(opaque)
            docs+=1
        sources[label]={"sha256":pin,"documents":docs,
                        "exact_complete_matches":{p:{k:len(counts[p,k]) for k in ("question","passage")} for p in expected}}
    print(json.dumps({"rows_checked":expected,"fit_corpus_manifest_sha256":sha(manifest_path),
                      "source_seal_sha256":sha(prep_path),"normalization":"NFKC casefold Unicode word tokens",
                      "search":"whole question and whole passage exact contiguous normalized token sequence",
                      "sources":sources,"gold_and_model_outputs_opened":False,"gpu_invocations":0},sort_keys=True))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:3]))

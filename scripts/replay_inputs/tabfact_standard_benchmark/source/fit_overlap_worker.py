"""Read-only fit overlap scan with a salted lookup, no raw benchmark source or labels."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import file_digest,sha256
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def documents(path,chunk=1<<20):
    sep=b"\n\x00\n"
    rest=b""
    with path.open("rb") as f:
        while block:=f.read(chunk):
            rows=(rest+block).split(sep)
            rest=rows.pop()
            yield from rows
    if rest:
        yield rest


def main(fit,lookup):
    manifest=fit/"manifest.json"
    ms=json.loads(manifest.read_bytes())
    index=defaultdict(list)
    salt=lookup["salt"]
    for i,(tag,prefix,length,d) in enumerate(lookup["lookup"]):
        index[tuple(prefix)].append((i,tag,length,d))
    @lru_cache(maxsize=1<<16)
    def small(t):
        return sha256((salt+"\0token\0"+t).encode()).digest()[:8].hex()
    def big(words):
        return sha256((salt+"\0phrase\0"+" ".join(words)).encode()).hexdigest()
    reports={}
    for domain in ("wiki","code","math"):
        k=f"{domain}-train"
        path=fit/f"{k}.bin"
        pin=sha(path)
        assert pin==ms["corpus"][k]["sha256"]
        hits={}
        docs=0
        for doc in documents(path):
            source=tuple(re.findall(r"\w+",normalize("NFKC",doc.decode("utf-8")).casefold()))
            transformed=[small(t) for t in source]
            for j in range(len(transformed)-2):
                candidates=index.get(tuple(transformed[j:j+3]))
                if candidates:
                    for i,t,n,v in candidates:
                        if i not in hits and len(source)-j>=n and big(source[j:j+n])==v:
                            hits[i]=t
            docs+=1
        h=Counter(hits.values())
        reports[domain]={"documents":docs,"sha256":pin,"full_salted_phrase_match_counts":{k:h[k] for k in lookup["expected"]}}
    print(json.dumps({"text_representations":"NFKC-casefold Unicode words over native claim or full flattened table",
          "rows_by_type":lookup["expected"],"rows_below_three_words_separately_unchecked":lookup["below_three_words"],
          "fit_manifest_sha256":sha(manifest),"source_roster_sha256":lookup["source_roster_sha256"],
          "fit_domains":reports,"scope":"exact normalized contiguous source text with hash verification",
          "raw_benchmark_source_transferred":False,"gold_labels_read":False,"remote_writes":0,"gpu_forwards":0},
          sort_keys=True))


if __name__=="__main__":
    main(Path(sys.argv[1]),EMBEDDED)

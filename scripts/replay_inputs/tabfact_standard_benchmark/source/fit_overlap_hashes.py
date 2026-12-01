"""Build a private salted hash-only lookup for complete TabFact table and native-claim strings."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize

BASE=Path(__file__).resolve().parent
SALT="kam-tabfact-standard-source-fit-match-v1"


def normalize_words(value):
    return tuple(re.findall(r"\w+",normalize("NFKC",value).casefold()))


def short_token(value):
    return sha256((SALT+"\0token\0"+value).encode()).digest()[:8].hex()


def phrase_hash(words):
    return sha256((SALT+"\0phrase\0"+" ".join(words)).encode()).hexdigest()


def main():
    rosters=BASE/"rosters-private"
    tables=json.loads((rosters/"tables.json").read_bytes())
    claims=json.loads((rosters/"claims.json").read_bytes())
    stats={"table":len(tables),"claim":len(claims)}
    skipped=Counter()
    lookup=[]
    for kind,values in (("table",(" ".join(cell for row in x["grid"] for cell in row) for x in tables.values())),
                        ("claim",(x["claim"] for x in claims.values()))):
        for text in values:
            w=normalize_words(text)
            if len(w)<3:
                skipped[kind]+=1
                continue
            lookup.append((kind,[short_token(x) for x in w[:3]],len(w),phrase_hash(w)))
    doc={"salt":SALT,"expected":stats,"below_three_words":dict(skipped),"lookup":lookup,
         "source_roster_sha256":sha256((BASE/"aggregate.json").read_bytes()).hexdigest()}
    out=BASE/"fit-hashes-private.json"
    with out.open("x") as file:
        json.dump(doc,file,sort_keys=True,separators=(",",":"));file.write("\n")
    print("Prepared length and salted-hash only",len(lookup),"source signatures.")


if __name__=="__main__":
    main()

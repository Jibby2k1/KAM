"""Generate bounded private opaque title-hash input for the original corpus custody host."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from archive_overlap import DOMAIN,QUARTERS,title_hash,require,validate_candidates
from extract_archive_titles import fold


def main(args):
    raw=args.identity.read_bytes()
    require(sha256(raw).hexdigest()==args.identity_sha256,"Wrong sealed local metadata candidate commitment")
    rows=json.loads(raw)
    require(set(rows)==set(QUARTERS) and all(len(x)<=16 for x in rows.values()),"Unbounded candidate identity file")
    hashes={q:[sorted({title_hash(fold(t)) for t in row["folded_title_family"]})
               for row in rows[q]] for q in QUARTERS}
    skeleton={"study":"kam-mature-wikipedia-exact-history-census-v1","title_hash_domain":DOMAIN,"quarters":hashes}
    validate_candidates(skeleton)
    encoded=(json.dumps(skeleton,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    with args.output.open("xb") as stream:
        stream.write(encoded)
    args.output.chmod(0o600)
    print("Candidate hash input SHA-256",sha256(encoded).hexdigest())


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--identity",required=True,type=Path)
    p.add_argument("--identity-sha256",required=True)
    p.add_argument("--output",required=True,type=Path)
    main(p.parse_args())

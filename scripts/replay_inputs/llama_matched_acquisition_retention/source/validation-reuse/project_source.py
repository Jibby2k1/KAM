"""Create private raw-digest to exact publisher identity projection from existing assets."""
from argparse import ArgumentParser
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import sys

E176=Path("/private/tmp/kam-dec01/native_matched_acquisition_e176")
RECEIPT="30ead723261ecae5299ae77369cf831ffe59fe0a09e095c96c0a237b87a4e678"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def main(out):
    sys.path.insert(0,str(E176))
    from old_capacity import code_docs,wiki_docs

    meta=E176/"metadata-v2"/"metadata-receipt.json"
    if sha(meta)!=RECEIPT:
        raise ValueError("Original publisher metadata changed")
    old=json.loads(meta.read_bytes())["old"]["members"]
    registry={}
    counts={}
    for domain,docs in (("wiki",wiki_docs),("code",code_docs)):
        source=E176/"old-payloads-private"/f"{domain}.parquet"
        pin=old[domain]
        if source.stat().st_size!=pin["payload_bytes"] or sha(source)!=pin["payload_sha256"]:
            raise ValueError("Original local publisher payload differs")
        seen={}
        n=0
        for item in docs(source):
            rec=seen.setdefault(item.raw_sha,{"normalized_sha256":item.norm_sha,"families":set(),"rows":0})
            if rec["normalized_sha256"]!=item.norm_sha:
                raise ValueError("Raw-to-normalized doc fingerprint is unstable")
            rec["families"].add(item.family)
            rec["rows"]+=1
            n+=1
        registry[domain]={k:{**v,"families":sorted(v["families"])} for k,v in seen.items()}
        counts[domain]=n
    record={"publisher_pointer_receipt_sha256":RECEIPT,"registered_source_body_sha256":{d:x["payload_sha256"] for d,x in old.items()},
            "original_publisher_documents":counts,"projection":registry}
    with out.open("x") as stream:
        json.dump(record,stream,indent=2,sort_keys=True)
        stream.write("\n")
    out.chmod(0o600)
    print("Private original publisher digest projection",sha(out),counts)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    main(parser.parse_args().out)

"""Download only the immutable two publisher members for source-only capacity."""
from hashlib import file_digest, sha256
from pathlib import Path
from urllib.request import Request, urlopen
import json

ROOT=Path(__file__).resolve().parent
RECEIPT="30ead723261ecae5299ae77369cf831ffe59fe0a09e095c96c0a237b87a4e678"
LIMIT=31_399_764


def hash_file(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def main():
    receipt=ROOT/"metadata-v2"/"metadata-receipt.json"
    require(hash_file(receipt)==RECEIPT,"Old source metadata changed")
    old=json.loads(receipt.read_bytes())["old"]["members"]
    require(sum(x["payload_bytes"] for x in old.values())==LIMIT,"Frozen old payload length changed")
    dest=ROOT/"old-payloads-private"
    dest.mkdir(mode=0o700,exist_ok=True)
    transferred=0
    for domain,entry in old.items():
        expected=entry["payload_bytes"]
        local=dest/(domain+".parquet")
        if not local.exists():
            url="https://huggingface.co/datasets/" + entry["repo"] + "/resolve/" + entry["revision"] + "/" + entry["payload_member"]
            with urlopen(Request(url,headers={"Accept-Encoding":"identity"}),timeout=45) as response:
                require(response.status==200 and response.geturl().startswith("https://"),"Non-exact object transport")
                available=min(expected,LIMIT-transferred)
                result=response.read(available)
                transferred+=len(result)
                require(len(result)==expected and sha256(result).hexdigest()==entry["payload_sha256"],"Bad pinned old-source member")
            with local.open("xb") as handle:
                handle.write(result)
            local.chmod(0o600)
        require(local.stat().st_size==expected and hash_file(local)==entry["payload_sha256"],"Pinned old-source bytes differ")
    print("Both bound old-domain publisher objects verified. Bytes:",LIMIT)


if __name__=="__main__":
    main()

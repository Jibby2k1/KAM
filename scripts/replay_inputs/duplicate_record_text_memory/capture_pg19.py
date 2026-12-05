"""Verify a byte-for-byte capture of the official PG-19 test books."""
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import re
import subprocess

root=Path(__file__).resolve().parent/"raw"
manifest=json.loads((root/"pg19-index.json").read_text())["items"]
assert len(manifest)==100 and len({x["name"] for x in manifest})==100
(root/"books").mkdir(exist_ok=True)


def grab(item):
    name=item["name"]
    assert re.fullmatch(r"test/[0-9]+\.txt",name)
    assert item["generation"].isdigit()
    target=root/"books"/Path(name).name
    if not target.exists():
        pending=target.with_suffix(".download")
        size=int(item["size"])
        subprocess.run(["curl","--fail","--silent","--show-error","--proto","=https",
                        "--max-time","35","--retry","2","--max-filesize",str(size),
                        "--output",str(pending),
                        f'https://storage.googleapis.com/deepmind-gutenberg/{name}?generation={item["generation"]}'],
                       check=True)
    else:
        pending=target
    raw=pending.read_bytes()
    assert len(raw)==int(item["size"])
    assert base64.b64encode(md5(raw,usedforsecurity=False).digest()).decode()==item["md5Hash"]
    if pending!=target:
        pending.rename(target)
    return dict(book=target.stem,sha256=sha256(raw).hexdigest(),generation=item["generation"],
                bytes=len(raw))


with ThreadPoolExecutor(max_workers=8) as pool:
    records=list(pool.map(grab,manifest))
receipt=root/"pg19-pin.json"
if receipt.exists():
    assert json.loads(receipt.read_text())==records, "published PG-19 pins differ from capture"
else:
    with receipt.open("x") as output:
        json.dump(records,output,sort_keys=True,indent=2)
        output.write("\n")

"""Capture one publisher WikiText test object after authenticating the immutable LFS pointer."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen


root=Path(__file__).resolve().parent
plan=json.loads((root/"metadata.json").read_bytes())
base="https://huggingface.co/"
request=Request(base+"api/datasets/"+plan["dataset"]+"/tree/"+plan["revision"]+"/"+plan["directory"],
                headers={"Accept-Encoding":"identity"})
with urlopen(request,timeout=20) as reply:
    metadata=reply.read(plan["maximum_metadata_bytes"]+1)
assert len(metadata)<=plan["maximum_metadata_bytes"]
files=[k for k in json.loads(metadata) if k.get("path")==plan["member"]]
assert len(files)==1
file=files[0]
pointer=file["lfs"]
size=pointer["size"]
pin=pointer["oid"]
assert 0<size<=plan["maximum_wiki_object_bytes"] and file["size"]==size and len(pin)==64
seal={"study":"E193-source-capacity-v1","publisher_revision":plan["revision"],
      "publisher_member":plan["member"],"expected_sha256":pin,"expected_bytes":size,
      "tree_response_sha256":sha256(metadata).hexdigest(),"tree_response_bytes":len(metadata),
      "design_sha256":sha256((root/"SOURCE_PROSPECTIVE.md").read_bytes()).hexdigest(),
      "body_opened_for_model":False}
with (root/"pointer-locked.json").open("x") as stream:
    json.dump(seal,stream,indent=2,sort_keys=True)
    stream.write("\n")
request=Request(base+"datasets/"+plan["dataset"]+"/resolve/"+plan["revision"]+"/"+plan["member"],
                headers={"Accept-Encoding":"identity"})
with urlopen(request,timeout=25) as reply:
    value=reply.read(plan["maximum_wiki_object_bytes"]+1)
assert len(value)==size and sha256(value).hexdigest()==pin
p=root/"wiki-publisher-test-private.parquet"
with p.open("xb") as stream:
    stream.write(value)
p.chmod(0o600)
print(f"Verified immutable WikiText test source using {len(metadata)} metadata and {size} publisher bytes.")

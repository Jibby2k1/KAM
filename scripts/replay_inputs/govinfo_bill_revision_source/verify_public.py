"""Verify the frozen calendar blocks, official file coverage and numeric gate."""
import json
from hashlib import sha256
from pathlib import Path

root=Path(__file__).resolve().parent
for line in (root/"SHA256SUMS").read_text().splitlines():
    wanted,filename=line.split()
    assert sha256((root/filename).read_bytes()).hexdigest()==wanted
metadata=json.loads((root/"receipts/metadata-receipt.json").read_bytes())
a=json.loads((root/"receipts/aggregate.json").read_bytes())
assert metadata["selection_sha256"]==a["known_source_plan_sha256"]
assert metadata["protocol_sha256"]==a["protocol_sha256"]
assert not (metadata["selected_body_contents_opened"] or a["model_run"] or a["passed"])
assert len(metadata["directory_receipts"])==8
assert all(r["selected"]==12 for r in metadata["counts"].values())
assert a["file_requests"]==a["files_received"]==288 and a["bytes"]==38458847
assert [x["stable"] for x in a["match"].values()]==[0,1,4,2]
assert sum(x["changed"] for x in a["match"].values())==0
assert all(sum(notes.values())==12 for notes in a["qualification"].values())
print("Verified exact roster commitments, version-coverage totals and source gate failure.")

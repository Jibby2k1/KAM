"""Authenticate the count-only Phase F stop and its recorded request budget."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
RECEIPT = "447341e24639a1a72b539cf0d71c266461ba51a84f944b06eb06a1f8ce09216e"
PROTOCOL = "786c1b57dea33687a865f0cd864d918617980778f4d4669c34524110e046195c"


def verify():
    data = (HERE / "phase-f-safe.json").read_bytes()
    assert sha256(data).hexdigest() == RECEIPT
    row = json.loads(data)
    assert sha256((HERE / "PROSPECTIVE_E317.md").read_bytes()).hexdigest() == row["prospective_sha256"] == PROTOCOL
    source = (HERE / "SOURCE_DESIGN_E317.json").read_bytes()
    assert sha256(source).hexdigest() == row["source_design_sha256"]
    assert json.loads(source)["frame"]["url"] == row["source_url"]
    assert row["phase"] == "F" and row["status"] == "phase_F_stopped"
    assert row["stop_category"] == "source" and row["stop_code"] == "gazetteer_identity_row_invalid"
    assert row["Wikidata_metadata_or_body_requests"] == row["population_fields_opened"] == 0
    assert row["identifiers_names_or_roles_emitted"] is False
    assert "owner_only_roster_sha256" not in row and "role_roster_sha256" not in row
    head, get = row["requests"]
    assert [head["method"], get["method"]] == ["HEAD", "GET"]
    assert head["http_status"] == get["http_status"] == 200
    assert head["response_bytes"] == 0
    assert head["content_length"] == get["content_length"] == get["response_bytes"] == row["total_response_body_bytes"] == 1206088
    assert 0 < get["response_bytes"] <= 2 * 1024**2
    starts = [datetime.fromisoformat(x["started_utc"]) for x in (head, get)]
    assert (starts[1] - starts[0]).total_seconds() >= 2
    print("E317 Phase F source stop and one-HEAD one-GET budget verified")


if __name__ == "__main__":
    verify()

"""Verify the E197 sealed development stop without natural cases or logits."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def pin(file):
    return sha256((ROOT / file).read_bytes()).hexdigest()


def read(file):
    return json.loads((ROOT / "receipts" / file).read_bytes())


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, file = line.split("  ", 1)
        assert pin(file) == expected, file
    source = read("source-receipt.json")
    seal = read("score-seal.json")
    terminal = read("terminal.json")
    admission = read("generated-admission.json")
    result = read("decision.json")
    assert source["role"] == seal["role"] == terminal["role"] == result["role"] == "dev"
    assert source["rows"] == result["rows"] == 96 and source["presentations"] == 384
    assert seal["source_receipt_sha256"] == result["source_receipt_sha256"] == pin("receipts/source-receipt.json")
    assert terminal["score_seal_sha256"] == result["score_seal_sha256"] == pin("receipts/score-seal.json")
    assert seal["admission_sha256"] == pin("receipts/generated-admission.json") and admission["go"]
    assert not admission["role_wire_opened"] and not seal["labels_consumed_by_runner"]
    assert result["aggregate_only"] and result["score_complete"]
    assert not result["competence"]["passed"] and not any(result["competence"]["checks"].values())
    by_model = result["by_checkpoint"]
    assert set(by_model) == {"0-untouched-pretrained"}
    m = by_model["0-untouched-pretrained"]
    assert all(v["complete_joint"] == 0 for v in m.values())
    pooled = m["all"]["times"]["both"]["pooled"]
    assert (pooled["joint"], pooled["edition"], pooled["value"], pooled["n"]) == (88, 95, 133, 192)
    oracle = result["deterministic_controls"]["all"]["typed_oracle"]
    assert oracle["complete_joint"] == 96 and set(oracle["pooled_correct"].values()) == {192}
    print("Verified E197 sealed development scores, deterministic controls and fail-closed held gate.")

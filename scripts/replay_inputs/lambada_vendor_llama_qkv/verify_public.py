"""Recheck the safe GPU aggregate without exposing the compiled bridge or weights."""
from hashlib import sha256
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "source"))
from verify_e230 import analyze


def main():
    receipt = (BASE / "receipts/terminal.json").read_bytes()
    digest = sha256(receipt).hexdigest()
    assert digest == "3791455402db34ac6136160d00e756ec4c145092222eb472663af834e99e5ed9"
    sealed = (BASE / "receipts/summary.json").read_bytes()
    assert sha256(sealed).hexdigest() == "416997ebc5e81f0d7a562624946a507bb99600bc7d9edc06a37b924b4de69d36"
    stage = BASE / "source/E230_STAGE.sha256"
    pin = sha256(stage.read_bytes()).hexdigest()
    for line in stage.read_text().splitlines():
        expected, path = line.split("  ", maxsplit=1)
        assert Path(path).name == path and sha256((stage.parent / path).read_bytes()).hexdigest() == expected
    z = json.loads(receipt)
    rederived = analyze(z, pin)
    rederived["terminal_sha256"] = digest
    assert rederived == json.loads(sealed)
    views = z["by_generated_view"].values()
    for key, expected in (("q_proj", (462290, 1695744)), ("k_proj", (470, 423936)),
                          ("v_proj", (1991, 423936))):
        samples = [r["fidelity"]["fused_vs_stock"]["compact40_actual"]["retained"][key] for r in views]
        assert (sum(x["changed_raw_coordinates"] for x in samples),
                sum(x["coordinates"] for x in samples)) == expected
    assert rederived["stock_and_fused_gates"]["joint_exact_generated_layer0_projection"] is False
    print("E230 source hashes, numerical fidelity and paired timing cases verified")


if __name__ == "__main__":
    main()

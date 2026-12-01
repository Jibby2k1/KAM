"""Verify scoped count and scheduling results without the private cluster data."""
import hashlib
import json
from math import isclose
from pathlib import Path

HERE=Path(__file__).resolve().parent
RECEIPTS=HERE/"receipts"
PEER=HERE.parent/"fewrel_smollm3_context_control"


def data(path): return json.loads(path.read_bytes())

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split("  ",1)
        assert sha(HERE/name)==digest
    report=RECEIPTS/"hpg-aggregate.json"
    out=data(report)
    file=RECEIPTS/"input-seal.json"
    assert out["input_seal_sha256"]==sha(file)
    assert data(file)["generated_pairs"]==10 and not data(file)["label_fields_present_in_reader"]
    run=data(RECEIPTS/"execution-seal.json")
    for name,digest in run["files_sha256"].items():
        mapped=RECEIPTS/name if name=="input-seal.json" else HERE/name
        assert sha(mapped)==digest
    assert out["naturally_scored"] and out["intact_context_transfer_gate"]
    c=out["canary"]
    assert c["explicit_generated_gate_passes"] and {x:y["correct_pooled_pairs"] for x,y in c["capability"].items()} == {
        "generic":0,"role_phrase":10,"assignment":7}
    assert c["full_vocab_projection_observed_bit_matches"]==c["full_vocab_projection_logit_values"]==8
    assert c["projection_choice_or_tie_changes"]==0
    receipts=(RECEIPTS/"hpg-scheduling.txt").read_text()
    assert "53698671|COMPLETED|joel.harley|hpg-rtx6000|" in receipts and "00:00:57|0:0" in receipts
    assert f"{sha(report)}  aggregate.json" in receipts
    assert f"{out['score_seal_sha256']}  score-seal.json" in receipts
    expected={"literal":58,"anonymized":45,"identity_only":44}
    for arm,n in expected.items():
        assert n==sum(group[arm]["correct_pooled_pairs"] for group in out["families"].values())
        assert isclose(out["pooled_pair_em"][arm],n/72)
    assert isclose(out["paired_comparisons"]["literal_minus_identity_only"]["point"],14/72)
    pair=data(RECEIPTS/"paired-context.json")
    assert pair["hp_aggregate_sha256"]==sha(report)
    other=[p for p in PEER.rglob("*.json") if sha(p)==pair["smollm3_aggregate_sha256"]]
    assert len(other)==1
    peer=data(other[0])["macro_pooled_pair_em"]
    assert isclose(peer["literal"],37/72) and isclose(peer["identity_only"],43/72)
    vv=pair["comparisons"]
    assert isclose(vv["reader_difference_in_context_effect"]["point"],20/72)
    assert vv["reader_difference_in_context_effect"]["paired_95_pct"][0]>0
    assert vv["reader_difference_in_name_removal_effect"]["point"]==0
    assert not pair["pretrained_backbone_effect_isolate"]
    print("Verified HPG completion, the generated gate and the paired 72-case natural results.")


if __name__=="__main__":
    main()

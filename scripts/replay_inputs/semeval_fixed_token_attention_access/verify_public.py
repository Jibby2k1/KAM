"""Verify intervention fidelity, aggregate effects and official job receipt."""
from hashlib import sha256
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
RECEIPTS = HOME/"receipts"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


for root in (HOME, RECEIPTS):
    for line in (root/"SHA256SUMS").read_text().splitlines():
        value,name=line.split()
        assert digest(root/name)==value

d=read(RECEIPTS/"aggregate.json")
sealed=read(RECEIPTS/"score-seal.json")
assert sealed["cpu_fixture_sha256"]==digest(RECEIPTS/"cpu-fixture.json")
assert sealed["generated_fixture_sha256"]==digest(RECEIPTS/"generated-fixture.json")
assert d["score_seal_sha256"]==digest(RECEIPTS/"score-seal.json")
assert not sealed["preopened_gold"]
for name in ("cpu","generated"):
    assert read(RECEIPTS/f"{name}-fixture.json")["passes"]
before=d["arms"]["explicit_ordinary"]
after=d["arms"]["explicit_hidden"]
assert before==d["arms"]["stock_ordinary"] and after==d["arms"]["explicit_hidden_mutated"]
assert before["pooled_pair_em"]==28/48 and after["pooled_pair_em"]==14/48
assert d["gate"] and d["pairs"]==48 and d["primary_delta"]==14/48
assert 0.16<d["paired_95pct"][0]<0.17 and .41<d["paired_95pct"][1]<.42
b=d["stock_to_explicit_ordinary_bridge"]
assert b["bf16_bit_matches"]==b["ab_logit_values"]==d["explicit_hidden_mutated_bits_exact"]==768
assert b["max_absolute_logit_delta"]==0 and d["stock_signed_margins_exact"]==384
assert d["mask"]["total_hidden"]==5948 and d["mask"]["minimum_per_prompt"]==1
s=(RECEIPTS/"scheduler.txt").read_text().splitlines()
assert len(s)==2 and s[1].startswith("53705373|COMPLETED|joel.harley|00:00:54|0:0|hpg-rtx6000|")
assert "gres/gpu=1" in s[1] and "RTX PRO 6000" in d["runtime"]["gpu"]
print("Verified 48 paired outcomes, exact mask isolation and stock parity, and the official job.")

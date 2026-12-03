"""Check independently authored new relation witnesses and v1 family accounting."""

from copy import deepcopy

from fixture_fact_swaps import encode, source
from qualify_fact_swaps_v2 import census, configure, old_role, registered

configure()
new = source(1)
new["question"] = "Where was the spouse of Film1 Ledger educated?"
new["evidences"][0] = ("Film1 Ledger", "spouse", "Person1 Writer")
new["evidences"][1] = ("Person1 Writer", "educated at", "City1")
new["context"][0][1][0] = "Film1 Ledger married Person1 Writer."
new["context"][1][1][0] = "Person1 Writer graduated from City1."
assert registered.candidate(new)
unwitnessed = deepcopy(new)
unwitnessed["context"][1][1][0] = "Person1 Writer lived near City1."
assert registered.candidate(unwitnessed) is None
wrong_question = deepcopy(new)
wrong_question["question"] = "Where did the spouse of Film1 Ledger work?"
assert registered.candidate(wrong_question) is None

a, b = (registered.candidate(source(i)) for i in (2, 3))
prior = registered.Exposure()
prior.register(registered.row_identity(a))
role = old_role(a.family)
assert census({a.family: [a, b]}, prior, set())[role]["one_remaining"] == 1
assert census({a.family: [a, b]}, prior, {a.family})[role]["previous_oracle_family"] == 1
assert registered.paired(a, b, encode) is not None
print("Verified exact new literal witnesses and v1-family reservation census.")

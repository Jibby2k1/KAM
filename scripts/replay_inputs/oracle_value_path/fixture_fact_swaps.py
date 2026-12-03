"""Generated unit checks. No publisher data, tokenizer checkpoint or HPG required."""

import itertools
import re

from qualify_fact_swaps import Exposure, ROLES, candidate, paired, qualify, role_of


def encode(text):
    vocabulary = encode.vocabulary
    return [vocabulary.setdefault(token, len(vocabulary) + 1)
            for token in re.findall(r"\w+|[^\w\s]", text)]


encode.vocabulary = {}


def source(index, variant=""):
    subject, bridge, answer = (f"Film{index} Ledger", f"Person{index} Writer", f"City{index}")
    first = f"{subject} was directed by {bridge}."
    second = f"{bridge} was born in {answer}."
    return {"id": f"fixture-{index}", "type": "compositional",
            "question": f"Where was {variant}the director of {subject} born?",
            "answer": answer, "evidences": [(subject, "director", bridge), (bridge, "place of birth", answer)],
            "context": [(subject, [first]), (bridge, [second]),
                        (f"Elsewhere{index}", [f"A local museum numbered {index} opened last year."])],
            "supporting_facts": [(subject, 0), (bridge, 0)]}


a, b = (candidate(source(i)) for i in (1, 2))
assert a and b and a.family == b.family
wire, key, background = paired(a, b, encode)
assert background == 2
assert "worlds" in wire and all(set(view) == {"bridge", "background"} for view in wire["worlds"])
world = {info["role"]: (view, info["endpoint"]) for view, info in zip(wire["worlds"], key["worlds"], strict=True)}
factual, native_label = world["factual"]
changed, new_label = world["changed"]
sham, sham_label = world["sham"]
assert new_label == 1 - native_label and sham_label == native_label
assert factual["background"] == changed["background"] and factual["background"] != sham["background"]
assert factual["bridge"] == sham["bridge"] and factual["bridge"] != changed["bridge"]
i, j = wire["bridge_edit"]
assert factual["bridge"][:i] == changed["bridge"][:i] and factual["bridge"][j:] == changed["bridge"][j:]
assert len(factual["bridge"]) == len(changed["bridge"]) == len(sham["bridge"])
assert len(factual["background"]) == len(changed["background"]) == len(sham["background"])

wrong = source(2)
wrong["context"][1][1][0] = "Person2 Writer read about City2."
assert candidate(wrong) is None
wrong = source(2)
wrong["question"] = "When was the director of Film2 Ledger born?"
assert candidate(wrong) is None
assert paired(a, b, lambda text: encode(text) + ([999999] if "Person2 Writer" in text else [])) is None
assert paired(a, b, encode, lambda _index: False) is None

rows = []
seen_roles = set()
for i in itertools.count(5):
    form = f"in recalled version {i} "
    ar, br = (source(2*i + j, form) for j in (0, 1))
    role = role_of(candidate(ar).family)
    if role not in seen_roles:
        rows.extend((ar, br))
        seen_roles.add(role)
    if seen_roles == set(ROLES):
        break
wanted = dict.fromkeys(ROLES, 1)
groups, stats = qualify(rows, encode, Exposure(), wanted, 1)
assert stats["qualified"] and stats["eligible"] == wanted
families = {group[0][1]["family"] for group in groups.values()}
assert len(families) == 3
all_source_ids = [key for group in groups.values() for key in group[0][1]["source_ids"]]
assert len(set(all_source_ids)) == 6
locked = Exposure()
locked.register({"id": rows[0]["id"], "question": rows[0]["question"], "paragraphs": []})
_, rejected = qualify(rows, encode, locked, wanted, 1)
assert not rejected["qualified"] and rejected["counts"]["prior_question"] == 1
assert all("fixture-" not in str(value) for value in stats.values())
print("Verified exact width and changed-token fence, witnessed answer flip, same-answer sham, "
      "role/family separation, and reserved-source rejection.")

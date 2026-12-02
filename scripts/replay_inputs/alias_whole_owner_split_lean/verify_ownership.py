"""Independent exhaustive source graph and visible-owner controls."""
from itertools import product
import json


owners = range(3)
roles = list(product((0, 1), repeat=3))
banks = [{i for i, b in enumerate(bits) if b} for bits in roles]
partitions = 0
banks_checked = 0
known_absent = 0
collapsed_ambiguous = 0
for flags in product((0, 1), repeat=9):
    roster = [{u for u in owners if flags[3 * a + u]} for a in owners]
    edges = [{j for j in owners if any(i in row and j in row for row in roster)} | {i} for i in owners]
    for i in owners:
        for j in owners:
            if i in edges[j]:
                edges[j] |= edges[i]
    for folds in roles:
        no_split = all(len({folds[u] for u in row}) <= 1 for row in roster)
        constant = all(folds[i] == folds[j] for i in owners for j in edges[i])
        assert no_split == constant
        partitions += 1
    for bank in banks:
        for row in roster:
            visible = row & bank
            assert visible <= row
            if row <= bank:
                assert visible == row
            if not row:
                assert not visible
            known_absent += int(bool(row) and not visible)
            collapsed_ambiguous += int(len(row) > 1 and len(visible) == 1)
            banks_checked += 1
print(json.dumps({"fold_assignments": partitions, "bank_and_title_checks": banks_checked,
                  "known_absent_instances": known_absent,
                  "globally_ambiguous_but_visibly_unique_instances": collapsed_ambiguous},
                 sort_keys=True, separators=(",", ":")))

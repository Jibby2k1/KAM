"""Cross-check all candidate evaluation sets on tiny binary prompt rosters."""
from itertools import combinations, product


def subsets(words):
    return [frozenset(group)
            for size in range(len(words) + 1) for group in combinations(words, size)]


def run():
    words = [p for depth in (0, 1, 2) for p in product((0, 1), repeat=depth)]
    candidates = subsets(words[1:])
    complete_checks = 0
    weighted_checks = 0
    state_checks = 0
    for targets in subsets(words):
        needed = frozenset(word[:i] for word in targets for i in range(1, len(word) + 1))
        ordered = sorted(needed, key=lambda word: (len(word), word))
        states = {(): 5}
        for node in ordered:
            states[node] = states[node[:-1]] * 7 + 3 * node[-1] + 1
        for word in targets:
            reference = 5
            for value in word:
                reference = reference * 7 + 3 * value + 1
            assert states[word] == reference
            state_checks += 1
        for evaluated in candidates:
            closed = all(len(node) == 1 or node[:-1] in evaluated for node in evaluated)
            covers = closed and targets - {()} <= evaluated
            if covers:
                assert needed <= evaluated
                for a, b in ((0, 0), (1, 0), (0, 1), (2, 3)):
                    required = sum(a * len(node) + b for node in needed)
                    available = sum(a * len(node) + b for node in evaluated)
                    assert required <= available
                    if a or b:
                        assert (available == required) == (needed == evaluated)
                    weighted_checks += 1
            complete_checks += 1
    assert (complete_checks, state_checks) == (8192, 448)
    print(f"Verified {complete_checks} roster/schedule pairs, {weighted_checks} weighted covers, "
          f"and {state_checks} deterministic target states.")


if __name__ == "__main__":
    run()

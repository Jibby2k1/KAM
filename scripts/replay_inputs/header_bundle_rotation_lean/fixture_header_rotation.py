"""Independent finite enumeration and generated cross-check of the pinned E637 renderer."""

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

RENDERER_SHA256 = "c6c60bd2b1f3db875653e4588e92dc14f3bdbb0f9ca9e478eb85c0dc1a2f3e7b"


def compositions(total):
    if total == 0:
        yield ()
    for first in range(1, total + 1):
        for remainder in compositions(total - first):
            yield (first, *remainder)


def rotation_motion(blocks):
    word = tuple(i for i, count in enumerate(blocks) for _ in range(count))
    if not word:
        return word, (), 0
    n, m = len(word), max(blocks)
    turn = word[m:] + word[:m]
    assert Counter(word) == Counter(turn)
    fixed = Counter(a for a, b in zip(word, turn) if a == b)
    assert all(fixed[i] == max(0, count - (n - m)) for i, count in enumerate(blocks))
    moved = n - sum(fixed.values())
    assert moved == min(n, 2 * (n - m))
    return word, turn, moved


def independent_enumeration():
    observations = Counter()
    for n in range(10):
        for blocks in compositions(n):
            word, _, optimum = rotation_motion(blocks)
            observations["contiguous_ordered_block_compositions"] += 1
            if n <= 7:
                brute = 0
                for perm in permutations(range(n)):
                    brute = max(brute, sum(word[i] != word[j] for i, j in enumerate(perm)))
                    observations["complete_ordinal_permutations"] += 1
                assert brute == optimum
                observations["compositions_with_brute_optimum"] += 1
    return dict(observations)


def sha(data):
    return sha256(data).hexdigest()


def exact_renderer_check():
    # The full source bytes ship with this replay. Verify before evaluating the generated fixture.
    payload = Path(__file__).with_name("pinned_render_e637.py").read_bytes()
    assert sha(payload) == RENDERER_SHA256
    namespace = {"__name__": "pinned_render_e637"}
    exec(compile(payload, "pinned_render_e637.py", "exec"), namespace)

    observations = Counter()
    ordinal_tie_case = False
    for example in range(64):
        groups = [
            ("37", False, [("α", "amount")] * (example % 6 + 1)
             + [("b", "amount")] * 2 + [("c", "amount")]),
            ("37", True, [("labels", "a"), ("labels", "b"), ("labels", "c")]),
            ("37", False, [("", "amount"), ("", "per cent")]),
            ("37", False, [("", "")] * 3),
            ("39", False, [("α", "stream"), ("α", "stream"), ("β", "stream"), ("β", "stream")]),
        ]
        rows = [((bare, *pair), header) for bare, header, pairs in groups for pair in pairs]
        rows.sort(key=lambda row: sha(repr((example, row)).encode()))
        values, headers = map(tuple, zip(*rows))
        banks, perm, report = namespace["render"](values, headers, sha(str(example).encode()))
        assert sorted(perm) == list(range(len(values)))
        assert Counter(banks["true"]) == Counter(banks["sham"])
        assert all(banks["sham"][i] == banks["true"][j] for i, j in enumerate(perm))
        # Independently group and measure motion. No renderer grouping or summary is reused.
        strata = defaultdict(list)
        for i, ((bare, row, col), kind) in enumerate(zip(values, headers)):
            strata[(bare, kind, bool(row), bool(col))].append(i)
        moved = 0
        for slots in strata.values():
            assert sorted(perm[i] for i in slots) == slots
            n, m = len(slots), max(Counter(values[i][1:] for i in slots).values())
            count = sum(values[i] != values[perm[i]] for i in slots)
            assert count == min(n, 2 * (n - m))
            moved += count
        query = "query: generated"
        def score(document):
            # Deliberately force ties to test score multiset and stable rank separately.
            residue = int(sha((query + document).encode()), 16) % 5
            return Fraction(residue, 7)

        true = [score(document) for document in banks["true"]]
        sham = [score(document) for document in banks["sham"]]
        assert Counter(true) == Counter(sham)
        assert sham == [true[j] for j in perm]
        def stable_rank(scores):
            return sorted(range(len(scores)), key=lambda i: (-scores[i], i))

        translated = [perm[i] for i in stable_rank(sham)]
        assert [true[i] for i in translated] == [true[i] for i in stable_rank(true)]
        ordinal_tie_case |= translated != stable_rank(true)
        assert report["changed_slots"] == moved
        observations["renderer_banks"] += 1
        observations["renderer_strata"] += len(strata)
        observations["renderer_slots"] += len(values)
        observations["renderer_changed_slots"] += moved
    assert ordinal_tie_case
    return dict(observations, different_ordinal_rank_witness=ordinal_tie_case,
                pinned_renderer_sha256=RENDERER_SHA256)


if __name__ == "__main__":
    receipt = {"generated_only": True, **independent_enumeration(), **exact_renderer_check()}
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))

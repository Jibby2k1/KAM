"""Invented tapes only. Run with python -B -W error fixture_content_checks.py."""

import unittest
from unittest.mock import patch

import numpy as np

import content_checks as checks
from content_checks import ReferenceInterval, TokenTape


def tape(words, boundaries=None):
    data = np.asarray(words, dtype=np.uint32)
    if boundaries is None:
        boundaries = [(0, len(data))] if len(data) else []
    return TokenTape(data, boundaries)


def start_mask(tape_, allowed):
    mask = np.zeros(len(tape_.words), dtype=bool)
    mask[allowed] = True
    return mask


def exact_occurrences(tape_, width, start=0, stop=None, mask=None):
    if stop is None:
        stop = len(tape_.words)
    for left, right in tape_.segments:
        for position in range(max(left, start), min(right, stop) - width + 1):
            if mask is None or mask[position]:
                yield position, tuple(tape_.words[position:position + width])


class ContentChecks(unittest.TestCase):
    def test_horner_and_wrapping(self):
        random = np.random.default_rng(732509)
        words = random.integers(0, 2**32, 338, dtype=np.uint32)[::2]
        words[0] = np.iinfo(np.uint32).max
        for width in range(16, 129):
            expected = []
            for pos in range(len(words) - width + 1):
                value = 0
                for word in words[pos:pos + width]:
                    value = (value * checks.BASE + int(word) + 1) % (1 << 64)
                expected.append(value)
            actual = checks.rolling_fingerprints(words, width)
            self.assertEqual(actual.dtype, np.dtype(np.uint64))
            self.assertEqual(actual.tolist(), expected)
        self.assertEqual(checks.rolling_fingerprints(words[:12], 16).tolist(), [])

    def test_instrument_boundaries_and_distinct_widths(self):
        native = tape(range(240))
        separate = tape(range(240), [(0, 40), (40, 100), (100, 240)])
        candidate = tape(range(240), [(0, 70), (70, 240)])
        refs = [
            ReferenceInterval(native, 0, 32, 16),
            ReferenceInterval(native, 32, 64, 16),
            ReferenceInterval(separate, 30, 52, 16),
            ReferenceInterval(native, 50, 80, 30),
            ReferenceInterval(native, 100, 228, 128),
        ]
        result = checks.find_reference_matches({"a": candidate, "b": native}, refs)
        self.assertEqual(result["a"][16].tolist(), list(range(17)) + list(range(32,49)))
        self.assertEqual(result["a"][30].tolist(), [])  # Candidate crosses its source boundary.
        self.assertEqual(result["b"][30].tolist(), [50])
        self.assertEqual(result["a"][128].tolist(), [100])
        self.assertNotIn(25, result["b"][16])  # Artificially joining the issued windows would admit it.
        self.assertNotIn(34, checks.find_reference_matches({"raw": native}, [refs[2]])["raw"][16])
        mask = {name: {width: start_mask(current, [11, 50, 100]) for width in (16,30,128)}
                for name, current in [("a", candidate), ("b", native)]}
        limited = checks.find_reference_matches({"a": candidate, "b": native}, refs, legal_starts=mask)
        self.assertEqual(limited["a"][16].tolist(), [11])
        self.assertEqual(limited["b"][30].tolist(), [50])

    def test_brute_force_varying_widths(self):
        rng = np.random.default_rng(6127)
        basis = rng.integers(0, 63, 350, dtype=np.uint32)
        reference = tape(basis, [(0,60),(65,190),(191,350)])
        candidate = tape(np.r_[basis[31:160], basis[140:300], basis[10:60]], [(0,200),(200,339)])
        refs = [ReferenceInterval(reference, int(start), int(start + width + 16), width)
                for width in (16,17,63,93,128) for start in (0,31,151)]
        masks = {"case": {ref.width: rng.integers(0,2,len(candidate.words),dtype=bool) for ref in refs}}
        outcome = checks.find_reference_matches({"case": candidate}, refs, legal_starts=masks)["case"]
        for width, candidates in outcome.items():
            truth = {words for ref in refs if ref.width == width
                     for _, words in exact_occurrences(ref.tape, width, ref.start, ref.stop)}
            expected = [start for start, words in exact_occurrences(candidate, width, mask=masks["case"][width])
                        if words in truth]
            self.assertEqual(candidates.tolist(), expected)

    def test_reference_collisions_checked_against_words(self):
        base = list(range(16))
        reverse = base[::-1]
        other = base[1:] + base[:1]
        with patch.object(checks, "BASE", 1), patch.object(checks, "_CHUNK", 1):
            reference = tape(base + reverse, [(0,16),(16,32)])
            query = tape(other + reverse + base, [(0,16),(16,32),(32,48)])
            self.assertEqual(checks.rolling_fingerprints(query.words[:16],16)[0],
                             checks.rolling_fingerprints(reference.words[:16],16)[0])
            result = checks.find_reference_matches({"a": query}, [
                ReferenceInterval(reference,0,16,16), ReferenceInterval(reference,16,32,16)
            ])
            self.assertEqual(result["a"][16].tolist(), [16,32])

    def test_repeat_classes_all_copies_exact_gaps_and_legal_masks(self):
        a = tape(np.r_[np.full(255,1), np.full(258,2), np.full(128,3)])
        b = tape(np.r_[np.full(127,3), np.full(128,4), np.full(128,2)])
        c = tape(np.r_[np.full(128,3), np.full(128,4)], [(0,64),(64,128),(128,256)])
        masks = {"a": start_mask(a,[0,127,255,257,383,385,513]),
                 "b": start_mask(b,[0,127,255]),
                 "c": start_mask(c,[0,128])}
        result = checks.find_repeated_128({"a":a,"b":b,"c":c},masks)
        self.assertEqual(result.exact_class_count, 2)
        self.assertEqual(result.starts["a"].tolist(), [255,257,383,385])
        self.assertEqual(result.starts["b"].tolist(), [127,255])
        self.assertEqual(result.starts["c"].tolist(), [128])
        # Exactly 128 apart triggers even with no second domain.
        alone = checks.find_repeated_128({"a":a}, {"a": start_mask(a,[255,383])})
        self.assertEqual(alone.exact_class_count, 1)
        self.assertEqual(alone.starts["a"].tolist(), [255,383])
        self.assertEqual(checks.find_repeated_128({"a":a}, {"a": start_mask(a,[255,382])}).exact_class_count, 0)

    def test_repeat_collisions_brute_force_and_empty(self):
        unique = np.arange(128,dtype=np.uint32)
        reverse = unique[::-1]
        a = tape(np.r_[unique, reverse, unique], [(0,256),(256,384)])
        b = tape(np.r_[np.arange(136,265,dtype=np.uint32), reverse, reverse, unique[1:], unique[:1]])
        c = tape([], [])
        samples = {"a":a,"b":b,"c":c}
        masks = {"a": start_mask(a,[0,1,128,129,255,256]),
                 "b": start_mask(b,[0,1,128,129,257,385]),
                 "c": start_mask(c,[])}
        reference = {}
        for name, current in samples.items():
            for start, words in exact_occurrences(current, 128, mask=masks[name]):
                reference.setdefault(words,[]).append((name,start))
        truth = [copies for copies in reference.values()
                 if any(n != m or abs(q-p) >= 128 for n,p in copies for m,q in copies)]
        with patch.object(checks, "BASE", 1):
            self.assertEqual(checks.rolling_fingerprints(unique, 128)[0],
                             checks.rolling_fingerprints(reverse, 128)[0])
            outcome = checks.find_repeated_128(samples,masks)
        self.assertEqual(outcome.exact_class_count, len(truth))
        for name, found in outcome.starts.items():
            self.assertEqual(found.tolist(),sorted(start for group in truth for key,start in group if key == name))
        self.assertEqual(checks.find_repeated_128({}, {}).exact_class_count, 0)
        self.assertEqual(checks.find_reference_matches({"a":a}, []), {"a":{}})

    def test_bad_inputs_fail(self):
        a = tape(range(256))
        with self.assertRaises(TypeError):
            TokenTape(np.array([1], dtype=np.int32), [(0, 1)])
        with self.assertRaises(ValueError):
            tape(range(10), [(0,5),(4,10)])
        with self.assertRaises(ValueError):
            ReferenceInterval(a,0,15,16)
        with self.assertRaises(ValueError):
            ReferenceInterval(a,0,200,129)
        with self.assertRaises(ValueError):
            ReferenceInterval(a,-1,20,16)
        with self.assertRaises(ValueError):
            ReferenceInterval(a,230,257,16)
        with self.assertRaises(ValueError):
            checks.find_repeated_128({"a":a},{})
        with self.assertRaises(TypeError):
            checks.find_repeated_128({"a":a},{"a":np.ones(256,dtype=np.int32)})
        with self.assertRaises(TypeError):
            checks.find_repeated_128({"a":a},{"a":np.ones(128,dtype=bool)})
        with self.assertRaises(ValueError):
            checks.find_reference_matches({"a":a},[ReferenceInterval(a,0,16,16)],
                                          legal_starts={"a":{128:start_mask(a,[])}})


if __name__ == "__main__":
    unittest.main()

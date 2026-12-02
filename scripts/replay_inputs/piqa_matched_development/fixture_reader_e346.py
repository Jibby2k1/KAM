"""Run generated score, projection, schedule, and admission checks without CUDA or native PIQA."""
import os
from time import monotonic
from unittest import TestCase, main

import torch

from common_e346 import BATCH, CONTINUATION, MODES, batches, census, coordinates
from read_e346 import CHECKS, Reader, admit, generated_batch


class CpuTorch:
    def __getattr__(self, name):
        f = getattr(torch, name)
        if name not in ('tensor', 'arange', 'full'):
            return f
        return lambda *a, **k: f(*a, **{**k, 'device': 'cpu'})


class GeneratedReader(Reader):
    torch = CpuTorch()
    letters = torch.tensor([1, 2])

    def __init__(self):
        self.timed_rows = 0

    def pack(self, rows, width):
        tokens = [[0] * (width - len(row['tokens'])) + row['tokens'] for row in rows]
        valid = [[False] * (width - len(row['tokens'])) + [True] * len(row['tokens']) for row in rows]
        mask = torch.tensor(valid, dtype=torch.bool)
        return torch.tensor(tokens), mask, (mask.long().cumsum(-1) - 1).clamp_min(0)

    def model_hidden(self, batch):
        tokens, mask, pos = batch
        return ((tokens * mask).cumsum(-1) + 2 * pos) % 11

    def project(self, hidden, row, col, *, reference):
        def head(x):
            return ((x[..., None] * torch.arange(1, 8) + 7 * torch.arange(7)) % 17).to(torch.bfloat16)
        return head(hidden)[row, col] if reference else head(hidden[row, col])

    def timed(self, rows, width, mode):
        self.timed_rows += len(rows)
        values = self.scores(rows, width, mode)
        return self.row_scores(values, mode), .001, values


class VerifyReader(TestCase):
    def test_independent_causal_gather_and_letter_projection(self):
        r = GeneratedReader()
        for mode in MODES:
            with self.subTest(mode=mode):
                rows = generated_batch(mode, 64, 7, (1, 2))
                cells, delta = r.generated_checks(rows, 64, mode, (1, 2))
                self.assertEqual(cells, dict.fromkeys(CHECKS, True))
                self.assertEqual(delta, 0)
                actual = r.scores(rows, 64, mode)
                for item, score in zip(rows, actual, strict=True):
                    ids = item['tokens']
                    def logits(n):
                        x = (sum(ids[:n]) + 2 * (n - 1)) % 11
                        return torch.tensor([(x * (a + 1) + 7 * a) % 17 for a in range(7)], dtype=torch.float32)
                    if mode in CONTINUATION:
                        expected = [logits(i).log_softmax(-1)[ids[i]] for i in range(item['prefix'], len(ids))]
                    else:
                        expected = logits(len(ids))[r.letters]
                    self.assertTrue(torch.equal(score, torch.as_tensor(expected)))

    def test_generator_extreme_width_keeps_causal_separator(self):
        for width, span in ((64, 63), (4096, 4094)):
            rows = generated_batch('full', width, span, (1, 2))
            self.assertEqual(len(rows), BATCH)
            self.assertTrue(all(len(row['tokens']) <= width and row['prefix'] >= 1 for row in rows))
            self.assertEqual(max(len(row['tokens']) - row['prefix'] for row in rows), span)

    def test_fixed_width_batches_repeat_only_registered_filler(self):
        rows = [{'ordinal': i, 'mode': m, 'solution': s, 'tokens': [1] * (20 + i % 8),
                 'prefix': 2 if m in CONTINUATION else None, 'chars': 5 if m in CONTINUATION else None}
                for i, m, s in coordinates(11)]
        geometry = [x for x in census(rows) if x['rows']]
        self.assertEqual([x['batches'] for x in geometry], [3, 3, 2, 2])
        self.assertEqual([x['fillers'] for x in geometry], [2, 2, 5, 5])
        seen = []
        for _, width, real, physical in batches(rows):
            self.assertEqual(width, 64)
            self.assertEqual(physical, real + [real[0]] * (BATCH - len(real)))
            seen.extend((x['ordinal'], x['mode'], x['solution']) for x in real)
        self.assertEqual(sorted(seen), sorted(coordinates(11)))

    def test_generated_admission_fails_on_one_numerical_check(self):
        rows = [{'mode': 'full', 'width': 64, 'batches': 11, 'maximum_solution_span': 6}]
        receipt = {'letter_token_ids': [1,2], 'physical_geometry': rows}
        mem = lambda: {'peak_allocated_bytes': 13, 'peak_reserved_bytes': 17}
        r = GeneratedReader()
        result = admit(r, receipt, monotonic(), mem)
        self.assertTrue(result['passed'])
        self.assertEqual(r.timed_rows, 3 * BATCH)
        self.assertFalse(result['native_wire_opened_before_admission'])

        real = r.generated_checks
        def corrupt(*args):
            checks, delta = real(*args)
            checks['causal_future_exact'] = False
            return checks, delta
        r.generated_checks = corrupt
        self.assertFalse(admit(r, receipt, monotonic(), mem)['passed'])


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    main(verbosity=2)

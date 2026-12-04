"""Exercise the extra observation against the complete pinned toy prefix."""

from contextlib import nullcontext
import unittest

import torch

from cube_hooks import represented_add
from fixture_capture_native_endpoints import CaptureFixture, ENGINEERING, invented, toy
from run_cross_geometry import capture_with_preadd, frozen


class CrossCaptureFixture(unittest.TestCase):
    def test_exact_original_and_donor_words_for_native_dtypes(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                model, stack = toy(tuple_boundary=True, strided=True, write_dtype=dtype)
                runtime = (model, stack, nullcontext)
                case = invented([21, 3])
                inputs = frozen.project_engineering_case(case, ENGINEERING, ordinal=0)
                reference = frozen.capture_native_endpoints(*runtime, inputs, device="cpu", hidden=8)
                native, preadd = capture_with_preadd(runtime, inputs, device="cpu", hidden=8)
                self.assertEqual(native.checks, reference.checks)
                for group in frozen.GROUPS:
                    for host, other in zip(frozen.HOSTS, frozen.HOSTS[::-1], strict=True):
                        own, donor = preadd[group][host], preadd[group][other]
                        self.assertEqual(own["x"].dtype, torch.bfloat16)
                        self.assertEqual(own["u"].dtype, dtype)
                        reconstructed = {
                            "stock": represented_add(own["x"], own["u"]),
                            "x": represented_add(donor["x"], own["u"]),
                            "u": represented_add(own["x"], donor["u"]),
                        }
                        for field, words in reconstructed.items():
                            self.assertTrue(frozen.same_words(words, native.banks[group][host][field]))
                            self.assertTrue(frozen.same_words(words, reference.banks[group][host][field]))
                self.assertEqual(model.model.layers[16].calls, 0)
                CaptureFixture().no_temporary_hooks(model, stack)

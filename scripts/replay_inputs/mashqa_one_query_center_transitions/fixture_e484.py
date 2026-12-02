"""Exact boundary fixtures in the coordinates used by the owner formulas."""
from fractions import Fraction as F
import json
from transition_e484 import fields

correctable = fields((0., 1., 5.), (0., 3., 2.), (0,), (1,))
assert correctable["raw"] == -1 and correctable["ideal"] == 1 and correctable["contrast"] == 2
balanced = fields((0., -1., 5.), (0., 1., 2.), (0,), (1,))
assert balanced["raw"] == balanced["ideal"] == 1 and balanced["contrast"] == 0
assert correctable["d"] == balanced["d"]
tied = fields((1., 2.), (3., 4.), (0,), (1,))
assert tied["ideal"] == 0 and tied["raw"] == -1
wrong = fields((0., 5.), (0., 3.), (0,), (1,))
assert wrong["ideal"] == -1 and wrong["raw"] == -5
rational = fields((0., 2.**-57), (1., 1.), (0,), (1,))
assert rational["ideal"] == -F(1,2**58)
print(json.dumps({"generated_only":True,"exact_bias_invariance_cases":1,
                  "strict_witness_positives":1,"zero_and_negative_direction_cases":3}, sort_keys=True))

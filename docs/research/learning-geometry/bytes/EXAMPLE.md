# Which token emits the next byte?

Run these commands from the directory containing both Python files. Python 3.9 or later needs only its standard library.

```sh
python3 -B -m unittest -v test_readout
python3 -B - <<'PY'
from math import exp
from test_readout import example, exact

r = example(b'ab')
total, full = exact(b'ab')
print(f'Retained mass {exp(r.log_mass):.2f} of {total:.2f}')
print(f'Unfinished share {r.partial_mass:.2%}')
for ch in 'abcdex':
    i = ord(ch)
    print(ch, f'boundary {r.N[i]:.3f}   mixture {r.M[i]:.3f}   exact {full[i]:.3f}')
PY
```

The toy model sees `ab`. At each cut the reader encodes the completed bytes afresh and looks for tokens that match the rest and emit at least one more byte. The model assigns the following masses, conditional on a fixed anchor.

| Completed tokens | Covering token | Next byte and mass | Kept in M |
|---|---|---|---|
| None | `abc` | `c` 0.20 | Yes |
| `a` | `bd` or `be` | `d` 0.12, `e` 0.04 | Yes |
| `ab` | `a` or `x` | `a` 0.05, `x` 0.15 | Yes |
| `a`, `b` | `b` | `b` 0.20 | No |

**M** retains 0.56 of 0.76 compatible mass. Its unfinished share is 0.36 / 0.56, or 64.29%. The discarded two-token encoding accounts for every vote for `b`. Exact enumeration gives `b` probability 0.263 while M gives it zero.

**N** assumes a boundary after canonical `ab`. **U** pools unfinished tokens and defaults to N when their mass is zero. **F** gives U a constant weight of 0.25 in this illustration. For calibration use `fit_weight` on separate pairs of observed-byte probabilities `(N[y], U[y])`, then freeze that weight. **C** keeps every cut's mass and replaces choices within each unfinished cut using training counts plus 0.5 per eligible token. **K** keeps only cuts whose completed token IDs begin the current canonical encoding, dropping the `a` cut here.

To use [readout.py](readout.py), supply visible bytes, nonempty byte spellings, a deterministic lossless encoder, a next-token probability function, raw counts, anchor IDs and a fixed weight. The completed canonical prefix must have positive model probability. Each output row indexes all 256 byte values. The retained histories can change with the prefix. This first-byte approximation gives no exact full-text marginal likelihood. The exhaustive check in [test_readout.py](test_readout.py) is for short examples only.

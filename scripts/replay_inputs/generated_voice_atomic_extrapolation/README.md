# Frozen attention over unmatched records

Frozen atomic scores predicted all ten observed sign-change boundaries within 256 fillers in both displayed candidate orders. No optimizer update was performed. Across 80 seed, target-voice, filler-voice, query-role and assignment strata, 40 had finite ideal sign onsets. The smallest was 60 fillers. The largest ideal onset, 50,863, lies outside the tested range. Forty strata had no finite onset under their fixed filler type.

A matching record contributes a signed score \(m\). An unmatched record contributes \(c\) to that same answer. Its contribution uses the sign of its own-role atomic score for same-role copies and the opposite sign for reversed roles. Under mean pooling with \(n\) copies, the signed result is \((m+nc)/(n+1)\). For opposing contributions, the ideal first nonpositive count is \(\lceil m/(-c)\rceil\). We sealed each prediction before scoring any new long context and checked both neighbors of all ten in-range predicted onsets. Across 1,000 outputs, the maximum absolute numerical error was `1.526e-5`. There were no predicted sign disagreements or borderline numerical ties, and A/B mirror error was zero.

| Unmatched fillers | Nonpositive output | Correct sign, below nominal `log(9)` | Correct sign, at least `log(9)` |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 160 |
| 48 | 0 | 124 | 36 |
| 64 | 4 | 140 | 16 |
| 128 | 4 | 152 | 4 |
| 256 | 20 | 136 | 4 |

All entries count the same grammar-level strata, five seeds and both layouts. The binary-logit threshold is uncalibrated. Loss of nominal confidence occurred before sign loss. Exact-record masking preserved every valid strict score on this grid, and the typed product control answered all 200 distinct valid presentations. We separately generated two-key and three-key exact duplicate records with agreeing own-role semantics. The raw head gave nominal margins above `log(9)` on all 160 scored duplicate presentations, while the fixed unique-key guard abstained on every one.

The head, input cues and original checkpoint bytes were unchanged. Per-record features were reused in chunks of at most 33 rows and concatenated for contexts up to 257 records. This is a computed and verified limit of additive score pooling in the given generated feature representation. It is not an estimate of natural-text context limits, address resolution, or calibration.

## Replay

Use Python 3.11 with PyTorch 2.10.0 and NumPy 2.4.6. Set `BALANCED` to the original balanced supervision aggregate file, `PILOT` and `STRESS` to the original public source directories, and `FROZEN_FIT` to the original balanced-schedule fit directory. Checkpoint bytes are intentionally outside this package.

```sh
python -B extrapolate.py fixture
python -B extrapolate.py plan --atomic "$BALANCED" --out local-plan.json
cmp analytic-plan.json local-plan.json
python -B extrapolate.py run --atomic "$BALANCED" --plan local-plan.json \
  --plan-sha256 c1bd735b60ce5d8e85c97da7bdc361a993ec77da3309355d5256802ada67afe9 \
  --pilot "$PILOT" --stress "$STRESS" --fit "$FROZEN_FIT" --out local-aggregate.json
cmp aggregate.json local-aggregate.json
```

Aggregate SHA-256 `f3907daa9a6d77c56e23e6ec3dcf231bc7f279dd4557c08a6765284c333a21f5`.

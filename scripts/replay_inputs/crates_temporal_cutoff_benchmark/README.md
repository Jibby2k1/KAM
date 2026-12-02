# Held crates.io cutoff and retrieval comparison

BM25 top-64 with an exact temporal reader recovered **43/45** held pairs across both cutoffs and both evidence orders. Top-16 recovered **26/45**, a difference of **37.78 percentage points**. The paired 95% interval over eight donor dyads was **[21.28, 58.14] points**, meeting the preregistered five-point and positive-lower-bound requirements. Removing any one dyad left a gain of 30.00–43.59 points.

| Held strict success across both cutoffs and evidence orders | 16 rows | 64 rows |
|---|---:|---:|
| All pairs | 26/45 | 43/45 |
| Changed latest record | 8/18 | 17/18 |
| Stable latest record | 18/27 | 26/27 |

Exact typed lookup on the complete two-crate bank matched 45/45 held pairs. Latest retained without the query cutoff matched 14/45 overall and 0/18 changed pairs. Largest plain SemVer after the correct cutoff matched 42/45. The three held discrepancies document the possibility of a version-order shortcut failure. Calibration had no such discrepancy, so estimating its frequency or designing a mechanism test would require new qualified source components.

All cutoff errors under each tested BM25 budget and order came from missing the gold row. Gold evidence recovery and exact cutoff accuracy agreed at 62/90 and 65/90 for top-16, and 87/90 and 90/90 for top-64, under the two orders. Under top-64, the shared interval reader credited 29/45 verified interval answers in both orders and reported insufficient evidence on the other 16. Removing the target crate's entire history while retaining the authentic donor produced 180/180 cutoff abstentions and 90/90 insufficient interval judgments across mirrored views.

The task uses append-only release evidence from two agreeing crates.io surfaces and two subsequent captures. It asks about the latest retained plain stable record by publication time at each prespecified cutoff. Its absence judgments cover only explicitly bounded intervals with complete retained evidence. Inference is conditional on these eight donor dyads and the observed archive. The study changes the retrieval budget under a fixed typed reader and supports a controlled evidence-recovery claim. Assessing latency, learned architecture or historical installability would require separate evidence. [Cargo sparse registry contract](https://doc.rust-lang.org/stable/cargo/reference/registry-index.html) · [Crates.io data access](https://crates.io/data-access).

## Reproduction with safe aggregates

```sh
shasum -a 256 -c E256_HELD_PUBLIC_STAGE.sha256
python3.11 -B verify_aggregate_e256.py | diff - independent-aggregate-verification.json
```

The verifier recomputes the net gain, class and time-bin sums, bounds for intersections of order-specific results, control counts, and the pass decision from the sealed aggregate. The dyad interval is attested by the original run and cannot be regenerated from aggregate totals alone. Replay the generated fixture against the unchanged original E256 public source/calibration package to test the exact held evaluator and bootstrap with synthetic data.

```sh
python3.11 -B fixture_held_e256.py --source-package "$ORIGINAL_E256_PUBLIC_REPLAY"
```

The original public calibration bundle SHA-256 is `ec5b2c0f8cee493749a4115f3baeeaf1bf4ef856e6a83f22c1eb03d940a6d734`. The original held execution used the reviewed scorer bundle `9f8d339b4d747b1caa08eca124bb6f007c56500db93fab2622a72810dac8a151` once, in local CPU custody, yielding held aggregate `d3db242048757b902a3359508ad4bb4f68d679d4471898d63c27ebc024befcdf`. All authenticated native input archives and the owner review artifact stay in that custody. The exact scorer source and lock are included for inspection and generated fixtures.

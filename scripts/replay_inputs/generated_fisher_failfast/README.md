# Early exact fallback for generated Fisher subspaces

The frozen precheck sends a case to the ordinary exact factor eigensolve when the first projected fifth Ritz value is at least half the fourth. The precheck runs after two QR-normalized operator products and uses the partial projected spectrum already produced by the adaptive routine. The previous residual and conditional certificate logic still decides whether to use the approximation on every other case.

The preregistered 24-case confirmation had 24 numerical passes, six of six wide-gap acceptances, one additional middle-gap acceptance, and 17 bitwise exact fallbacks on the local machine. Sixteen of the exact fallbacks occurred at the precheck without rejecting any previously accepted case. The maximum relative error across operator audits was 1.20 × 10⁻¹⁵ rounded up. The lowest accepted overlap was 0.999964 and the highest normalized invariance residual was 0.002347 rounded up. For rank-four ties, exact fallback gives the same output as the pinned ordinary factor solve on this host. Multiple rank-four projectors can be valid inside such an eigenspace.

| Width | Exact wall | Unchanged adaptive wall | Early fallback wall | Paired wall saving | Paired process CPU saving | Early acceptance | Early / exact traced peak | Practical gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 128 | 6.733 ms | 9.670 ms | 7.252 ms | −7.56% | −7.59% | 2/8 | 1.00071× | Fail |
| 256 | 36.436 ms | 37.439 ms | 32.492 ms | +11.94% | +11.90% | 3/8 | 1.00019× | Pass |
| 384 | 97.165 ms | 100.979 ms | 92.562 ms | +4.03% | +4.01% | 2/8 | 1.01941× | Fail |

The 384-wide mix missed the primary 5% gate. It won 10 of 12 paired blocks on both clocks and used 456 fallback operator columns across its six exact fallbacks, down from 832 with the unchanged adaptive route. One held-out middle-gap case reached the precheck with a ratio under 0.5 and ran the remaining range and certification steps, using 276 operator columns before exact fallback. The estimated 384-wide conditional break-even was 20.30% acceptance on wall time and 20.13% on process CPU. To reach a 5% average saving at the same conditional branch costs and per-case exact baseline, the respective break-even rates would be 26.10% and 25.92%. These arithmetic thresholds describe this measured mixture's costs. An applied workload would need to measure its own mixture as well as meet the separate jitter and allocation gates.

Timings cover the complete eight-case width-specific mixture per block, including factor construction and solution. Runs used an Apple M5 with one OpenBLAS 0.3.34 thread on a shared local host. The median paired difference is scaled by the exact arm's block median. The separate memory measurement covers Python and NumPy allocator-tracked memory. The width-256 result is scoped to this generated mixture and its observed 37.5% acceptance. Other hardware and actual-model spectra require independent measurements.

## Frozen-checkpoint trace diagnostic

The same cutoff would retain the valid K1 association approximation at ratio 0.45662 and send the valid K1 transition approximation at 0.63488 to exact fallback. Both T1 cases already used exact fallback and would take it earlier at ratios 0.76171 and 0.91608. These are retrospective branch decisions computed solely from four published first-Ritz traces from one frozen checkpoint pair on generated inputs. The original two-arm transfer gate remains negative. [Prior frozen-checkpoint replay](../generated_fisher_actual_model/README.md)

## Reproduce

Run these commands from the KAM root. Use fresh `archive` and `deps` destination paths and a repo checkout with the original LD08 audit Git object available. The replay pins previous source bytes and hashes, uses `dense_factor_exact` directly, and inserts the precheck into the authenticated adaptive source at runtime.

```sh
replay=scripts/replay_inputs/generated_fisher_failfast
python3.11 -B "$replay/archive.py" --prepare "$archive"
python3.11 -B scripts/replay_kam_generated_fisher.py prepare --work "$deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python3.11 -B "$replay/replay_numerics.py" --work "$archive" --parent "$deps/fixed" --adaptive "$deps/adaptive" --repo .
```

`archive.py` verifies the digests, recomputes timing and gate arithmetic, and checks the separate retrospective. `replay_numerics.py` requires NumPy and threadpoolctl. An independent replay regenerated all 24 exact fixture hashes and all 24 numerical rows from the prepared public archive. Fixture hashes can vary across numerical stacks. Use the `freeze` and `run` actions of `failfast.py` with the same explicit dependencies and a new `--work` directory to generate platform-specific timings and receipts. [Generated timing receipt](../../../results/general_benchmarks_evidence_loss/ld-generated-fisher-failfast-summary.json.gz), [independent numerical replay receipt](../../../results/general_benchmarks_evidence_loss/ld-generated-fisher-failfast-independent-replay.json), [frozen-checkpoint trace diagnostic](../../../results/general_benchmarks_evidence_loss/ld-generated-fisher-failfast-model-retrospective.json)

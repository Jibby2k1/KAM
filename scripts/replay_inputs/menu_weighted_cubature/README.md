# E662 exact weighted BF16 midpoint cubature

The generated E659 census found that E655's nearest equal-weight complementary pair missed the 1/16 jitter radius in all 2,048 menu bands. E662 freezes two different weighted constructions on that same generated menu geometry. Both maintain an exact weighted midpoint and use only the two adjacent BF16 brackets at each active coordinate.

## Why the weighted constructions work

For exact midpoint m with nearest BF16 brackets l,u, an active coordinate needs upper-word total weight p=(m−l)/(u−l). The common-threshold construction uses a single T on [0,1) across the full physical B8 layout and writes upper iff T<p. Its finite states correspond to positive-width intervals between the sorted distinct thresholds. The binary-weight construction instead uses positive shared weights 1/2,1/4,…,1/2^b and a final 1/2^b, where b is the largest reduced denominator exponent appearing in that physical B8. A column's binary digits choose the upper word. All-lower carry states and other identical complete states are merged by exact addition of their positive weights. Already representable coordinates stay fixed, including the declared zero-bit rule.

These distributions have exact mean m in every coordinate. Their expected squared distance to m is `(m−l)(u−m)` coordinate by coordinate. For any BF16-supported coordinate Z with mean m, adjacent brackets give `(Z−l)(Z−u)≥0`. Expanding its expectation gives the same expression as a lower bound on `E[(Z−m)^2]`. Summing proves the shared expected squared radius is minimal. The two distributions can differ in their largest individual state radius. For any affine suffix F their weighted output equals F evaluated at the complete numeric midpoint, given exact weighted reduction and unchanged off-band state. This identity applies to an actual weighted readout only if those inputs and reduction are separately realized.

## Generated engineering stop

| Construction | Exact B8 support total | Per-layout range | Median support |
| --- | ---: | ---: | ---: |
| Common thresholds | 46,455 | 159–208 | 182 |
| Binary before merging | 4,340 | 12–127 | 15 |
| Binary with duplicate whole-state merging | 3,736 | 12–18 | 14 |

All 2,048 menu bands pass the 1/16 radius for both the optimal RMS radius and each construction's largest state radius. Across early and late menu, the worst ratios to the full donor distance are about .01474 in RMS radius, .01525 for the threshold state's maximum radius, and .01524 for the binary state's maximum radius. The exact upper bounds on squared ratios are recorded in the generated receipt.

Both stencils exceed the registered 640 B8-call companion allowance and the 2,432 B8-call endpoint-only allowance. This stops these two constructions under the existing engineering cap. Their support counts do not lower-bound all exact midpoint stencils. For example, choosing k common weights supplies at most 2^k−2 different nontrivial upper-word subset sums. That counting bound is much weaker than either measured support tally in this census and leaves a separate small-support feasibility question.

The generated scan covers 58,720,256 menu coordinates at 256 full B8 layouts with eight wide fallback bands. Small exact fixtures materialize both complete stencils, compute affine cancellation and expected squared jitter via rational arithmetic, merge exact duplicate binary states, and exercise signed zero and exponent gaps. Four complete band audits independently replay all moments on the Python oracle. The full scan does not materialize stencil points. It used about 3.16 seconds and 129 MiB peak RSS on the local host. These clocks do not estimate physical suffix runtime.

## Reproduction

Use Python 3.11 and NumPy with a C++17 compiler supporting 128-bit integers. On the receipt host, pass the installed macOS 15.4 SDK explicitly. The source checks reproduce the exact small and full generated counts and calculate a new local timing receipt.

~~~sh
E662_MAC_SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk sh check.sh /absolute/python3.11 clang++
~~~

The sealed E655 design and its equal-weight result retain their own scope and thresholds. E662 has no owner role, native activation, or physical response result.

# E659 exact BF16 renderer and full generated census

The worker renders the fixed E655 quarter, half and three-quarter points from immutable BF16 endpoints. Only a menu-occupied band gets the two complementary midpoint writes. A separate audit checks nearest-even rounding cells, exact endpoint and signed-zero rules, and whether any closer balanced pair is feasible. The geometry and thresholds are inherited from the registered E655 prospect.

## Exactness and workload

A common-shift C++ integer path covers bands whose nonzero endpoint shifts span at most 40. The scale is the minimum nonzero shift minus two, clipped at zero. Thus dyadic quarter points lie on that integer grid unless the grid already uses the global BF16 minimum unit. The nearest-rounded output then remains a BF16 encoding of a local grid point. For complement search at a coarser grid, a candidate off that grid requires its complementary coordinate to be off the grid as well. Both such words would have magnitude below 128 grid units. The midpoint would therefore be a represented integer with magnitude below 128 grid units. When the midpoint needs a different pair, restricting the search to the common grid loses no closer solution. The audit checks for any closer solution by enumerating reflected band rectangles strictly above the lower claimed word. The search and this no-closer certificate differ in traversal.

The wide fallback uses the pinned Python E655 arbitrary-precision oracle, with an independent dyadic rounding-cell check and complementary-lattice exclusion. The C++ path bounds aligned endpoint magnitudes below 2^50 and accumulates products in signed 128-bit integers. The Python layer verifies every exact residual decomposition and computes the gates using integer comparisons. Signed zeros retain the oracle's underlying bit policy. The compiler and NumPy setup is local and requires no external libraries or installation.

The one-process generated census audited 4,096 full bands, including 117,440,512 raw coordinates and 58,720,256 menu coordinates with balanced writes. Eight deliberately wide bands used the exact fallback. Four extra full-band moment reconstructions agree with the compiled or wide-path audit. The small audit separately checks 19,719 word pairs against the original oracle.

## Generated disposition

| Position and occupancy | Raw ray qualified | Balanced radius qualified |
| --- | ---: | ---: |
| Early menu | 1,024/1,024 | 0/1,024 |
| Late menu | 1,024/1,024 | 0/1,024 |
| Early neutral | 1,022/1,024 | — |
| Late neutral | 1,024/1,024 | — |

Both raw failures were the deliberately inserted adjacent-lattice negative control. Raw gates pass every generated context and stratum. The complementary words satisfy the affine null in every menu band, while all menu bands miss the registered radius. The generated result therefore leaves the E655 near-ray balanced interpretation unqualified. It provides no assessment of future captured activations.

An explicitly post-run decomposition counts the radius contribution of coordinates forced back to both original endpoints. Even excluding those coordinates, the remaining radius contribution alone exceeds the registered bound in all 2,048 menu bands. Endpoint fallback by itself exceeds the bound in eight early and zero late menu bands. All counts use exact integer comparisons and preserve the original thresholds.

## Engineering timing

Local rendering and audit took 6.72 seconds across all 128 generated families. The slowest family took 0.584 seconds, including wide fallback, implying a conservative 74.77-second renderer component if every family runs at that speed. Peak process RSS was 159.0 MiB. Wall clocks are descriptive and can vary between local executions.

The 1,800-second E655 cap with 25% reserve permits 1,440 seconds for setup, capture, rendering, and physical scoring before reserve. The authenticated E644 historical analog retains its existing capture and matching costs and adds the generated E659 worst-family renderer estimate. It places the fixed 2,944-call plan at about 417 seconds with reserve, or 424 seconds when charging the 3,072-call hard cap. This is capacity planning. Actual E655 commissioning must verify new capture spectra, renderer qualification and physical timing.

## Reproduction

Use Python 3.11, NumPy and a C++17 compiler supporting 128-bit integers. The macOS receipt used Apple Clang 21 with the installed macOS 15.4 SDK because this host's default SDK and linker disagree. Linux tools use the ordinary shared-library build. The exact census and radius explanation are checked byte for byte. Fresh timing is measured separately.

~~~sh
E659_MAC_SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk sh check.sh /absolute/python3.11 clang++
~~~

The program accepts generated endpoints and emits aggregate diagnostics. The renderer API accepts polarity bytes defined by its caller. The generated polarity fixture and this numerical replay establish no later role roster, physical polarity scheme or GPU run.

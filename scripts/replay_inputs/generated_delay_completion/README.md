# Structural transfer from noisy copy answers

The held-out copy codes use the same four high digits and eight low digits as the small decoder study. The estimator sees each known code, its allowable context tokens, and the observed answer token. For each known code, it counts how often each candidate lag contains the observed answer and keeps a modal lag. No numerical address is supplied to the fit. The structured arm combines three known coordinates for each missing code and takes the median over its 12 complete rectangles. The categorical control chooses a single fallback lag from the same training agreement counts for every missing code. A secondary least-squares fit imposes the same high-plus-low structure.

| Noisy label fraction | Observations / known code | Median rectangles, all eight addresses correct | Least squares, all eight correct | Categorical, all eight correct |
| ---: | ---: | ---: | ---: | ---: |
| 15% | 4 | 135/256 | 18/256 | 0/256 |
| 15% | 8 | 256/256 | 214/256 | 0/256 |
| 15% | 16 | 256/256 | 255/256 | 0/256 |
| 30% | 16 | 255/256 | 241/256 | 0/256 |

The registered row is 16 observations at 15% label error. It clears the 80% exact-all floor and the 70-point paired difference floor. The paired empirical bootstrap is degenerate because each stream has the same binary outcome difference. An exact two-sided binomial interval for 256/256 structured successes is 98.57% to 100% under independent streams. It concerns this generator and does not quantify real-world performance.

Every test reads distinct independently generated clean canvases under the same inferred addresses for the compared estimators. Mapping the selected integer addresses from offsets +193 and −241 reproduces all the same answers. The data use a known address coordinate and an explicit additive hypothesis class. The contrasting trained decoder [missed transfer on novel digit combinations](../contextual_qk_rotary_copy_transfer/README.md). [Registered design](protocol.json) · [Aggregate](aggregate.json) · [Lean identifiability](../delay_completion_lean/README.md)

Replay with Python 3.11 and NumPy 2.4.6. Only source, hashes and aggregate metrics are included.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B completion.py --fixture
python -B completion.py --output new.json
cmp new.json aggregate.json
~~~

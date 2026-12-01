# Decision-only shared-prefix timing on generated inputs

Six fresh generated token geometries tested the one-shot shared-prefix path
against full batching on local Apple GPU with pinned BF16 SmolLM2 and MLX.
Each shape used two warm checks and six paired timed blocks. This study
prespecified exact A/B decisions and exact tie status, a median elapsed ratio
of at most 0.90 with at least five of six blocks at that bound, and a median
incremental active memory ratio of at most 1.25. Times start at ready host
tokens and include device array construction, prefill, any cache work,
readout and synchronized return. The earlier strict bit-admission failure
has its own unchanged receipt.

| Batch | Total tokens | Shared tokens | One-shot/full wall | One-shot/full peak | Passing time blocks | Combined gate |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 2 | 192 | 48 | 1.103 | 1.287 | 0/6 | Fail |
| 2 | 192 | 144 | 0.865 | 1.191 | 5/6 | Pass |
| 4 | 384 | 192 | 0.669 | 1.161 | 6/6 | Pass |
| 4 | 384 | 288 | 0.517 | 1.078 | 6/6 | Pass |
| 8 | 640 | 320 | 0.588 | 2.449 | 6/6 | Fail |
| 8 | 640 | 480 | 0.344 | 2.311 | 6/6 | Fail |

All 168 paired timed A/B decisions agreed and no ties occurred. Raw floats
changed in 126 of 336 timed comparisons and 42 of 112 warm comparisons.
The largest timed differences were 0.1875 for both a logit and an A/B margin.
Same-arm repeats were bit-exact. Both batch-eight shapes exceeded the memory
cap, including the 75% overlap case. These measurements apply to generated,
uniform-length A/B choice on the registered device and model. Calibrated
probabilities, general generation and natural task quality were outside scope.

~~~sh
python3 verify_public.py
python3 replay.py --static-check
~~~

The fixture needs NumPy. A full offline replay uses Python 3.10 or newer and
the pinned --deps and --model paths with a fresh --output. Retained data are
aggregate timing, numerical counts and exact replay code.

# Held pretraining scorecard

All losses use canonical encoded bits per UTF-8 byte. The two tokenizers encode the same raw target text using different numbers of tokens. Dot and radial attention are parameter-matched within each tokenizer and embedding choice. Untying adds a separate output table.

The matched-byte comparison uses update 256 in every arm. The time comparison uses the last saved checkpoint within 56.19 seconds of recorded CPU optimizer time. Selected updates are 64 (12 fits), 128 (11 fits), 256 (1 fits). The measurements apply to this hardware and training run.

## Matched training bytes

### Held web hosts

256 groups · 304,886 target bytes · 3 paired seeds.

| Tokenizer | Embeddings | Dot | Radial | Radial gain and interval |
| --- | --- | ---: | ---: | --- |
| word-boundary | tied | 3.100525 | 3.103436 | -0.002910 [-0.007767, +0.000626] |
| word-boundary | untied | 2.972735 | 2.982510 | -0.009775 [-0.019863, -0.004882] |
| byte-stream | tied | 3.225233 | 3.225423 | -0.000190 [-0.000384, -0.000071] |
| byte-stream | untied | 3.224621 | 3.224819 | -0.000197 [-0.000353, -0.000091] |

| Interaction | Effect and interval |
| --- | --- |
| Tokenizer interaction | +0.006149 [+0.003656, +0.009683] |
| Embedding interaction | -0.003436 [-0.010153, +0.001336] |
| Three-way interaction | +0.006857 [-0.002616, +0.020262] |

### Congressional Research Service reports

128 groups · 2,373,861 target bytes · 3 paired seeds.

| Tokenizer | Embeddings | Dot | Radial | Radial gain and interval |
| --- | --- | ---: | ---: | --- |
| word-boundary | tied | 3.459186 | 3.464349 | -0.005163 [-0.013595, +0.000223] |
| word-boundary | untied | 3.337453 | 3.346409 | -0.008956 [-0.026309, +0.001151] |
| byte-stream | tied | 3.611852 | 3.611987 | -0.000135 [-0.000291, -0.000038] |
| byte-stream | untied | 3.611233 | 3.611365 | -0.000132 [-0.000247, -0.000049] |

| Interaction | Effect and interval |
| --- | --- |
| Tokenizer interaction | +0.006926 [+0.002233, +0.013148] |
| Embedding interaction | -0.001895 [-0.013176, +0.007334] |
| Three-way interaction | +0.003795 [-0.014572, +0.026309] |

The preregistered joint screen **did not pass** in this view.

## Matched observed training time

### Held web hosts

256 groups · 304,886 target bytes · 3 paired seeds.

| Tokenizer | Embeddings | Dot | Radial | Radial gain and interval |
| --- | --- | ---: | ---: | --- |
| word-boundary | tied | 3.384757 | 3.384802 | -0.000045 [-0.000085, -0.000019] |
| word-boundary | untied | 3.383795 | 3.383833 | -0.000038 [-0.000083, -0.000002] |
| byte-stream | tied | 3.229664 | 3.229684 | -0.000020 [-0.000043, -0.000004] |
| byte-stream | untied | 3.229410 | 3.227440 | +0.001970 [-0.000030, +0.007800] |

| Interaction | Effect and interval |
| --- | --- |
| Tokenizer interaction | +0.001016 [-0.000011, +0.003943] |
| Embedding interaction | +0.000999 [+0.000001, +0.003920] |
| Three-way interaction | +0.001984 [-0.000018, +0.007830] |

### Congressional Research Service reports

128 groups · 2,373,861 target bytes · 3 paired seeds.

| Tokenizer | Embeddings | Dot | Radial | Radial gain and interval |
| --- | --- | ---: | ---: | --- |
| word-boundary | tied | 3.693748 | 3.693733 | +0.000014 [-0.000035, +0.000072] |
| word-boundary | untied | 3.692777 | 3.692766 | +0.000010 [-0.000024, +0.000059] |
| byte-stream | tied | 3.613267 | 3.613312 | -0.000046 [-0.000094, -0.000016] |
| byte-stream | untied | 3.613001 | 3.610853 | +0.002148 [-0.000046, +0.008121] |

| Interaction | Effect and interval |
| --- | --- |
| Tokenizer interaction | +0.001039 [-0.000065, +0.004001] |
| Embedding interaction | +0.001095 [-0.000004, +0.004095] |
| Three-way interaction | +0.002198 [-0.000025, +0.008205] |

The preregistered joint screen **did not pass** in this view.

Intervals use paired seed and source-group resampling with simultaneous bounds within a view.
The joint screen requires both a same-direction interaction and a matched radial gain above 0.005 bits per byte on both held sources.

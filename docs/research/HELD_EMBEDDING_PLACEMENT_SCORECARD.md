# Matched rank-eight embedding scorecard

All arms score the same raw held bytes after 256 updates. Dot and radial use identical parameter counts within each architecture. Input and output each add 17,904 parameters to the tied baseline. Lower loss is better.

## Web

256 groups · 304,886 target bytes per seed · three paired seeds.

| Tokenizer | Attention | Tied | Untied | Rank-eight input | Rank-eight output |
|---|---|---:|---:|---:|---:|
| word-boundary | dot | 3.10053 | 2.97273 | 3.00672 | 3.09718 |
| word-boundary | radial | 3.10344 | 2.98251 | 3.00701 | 3.09996 |
| byte-stream | dot | 3.22523 | 3.22462 | 3.22522 | 3.22532 |
| byte-stream | radial | 3.22542 | 3.22482 | 3.22541 | 3.22552 |

| Tokenizer | Attention | Output gain over input | Input gain over tied | Input cost vs. untied |
|---|---|---:|---:|---:|
| word-boundary | dot | -0.09047 [-0.10417, -0.08065] | +0.09381 [+0.08584, +0.10404] | +0.03398 [+0.02715, +0.04315] |
| word-boundary | radial | -0.09295 [-0.10743, -0.07805] | +0.09643 [+0.08873, +0.10706] | +0.02450 [+0.00865, +0.04273] |
| byte-stream | dot | -0.00011 [-0.00022, +0.00000] | +0.00002 [+0.00001, +0.00002] | +0.00060 [+0.00053, +0.00067] |
| byte-stream | radial | -0.00011 [-0.00025, +0.00001] | +0.00002 [+0.00001, +0.00002] | +0.00059 [+0.00051, +0.00070] |

| Tokenizer | Attention | Input removal cost | Output removal cost |
|---|---|---:|---:|
| word-boundary | dot | +0.17485 [+0.13038, +0.21642] | +0.01402 [+0.01031, +0.01823] |
| word-boundary | radial | +0.17327 [+0.13702, +0.21407] | +0.01535 [+0.01224, +0.01880] |
| byte-stream | dot | +0.00001 [+0.00001, +0.00002] | +0.00096 [+0.00038, +0.00151] |
| byte-stream | radial | +0.00001 [+0.00001, +0.00002] | +0.00096 [+0.00038, +0.00150] |

## Congressional Research Service

128 groups · 2,373,861 target bytes per seed · three paired seeds.

| Tokenizer | Attention | Tied | Untied | Rank-eight input | Rank-eight output |
|---|---|---:|---:|---:|---:|
| word-boundary | dot | 3.45919 | 3.33745 | 3.36132 | 3.46215 |
| word-boundary | radial | 3.46435 | 3.34641 | 3.36158 | 3.46006 |
| byte-stream | dot | 3.61185 | 3.61123 | 3.61184 | 3.61209 |
| byte-stream | radial | 3.61199 | 3.61137 | 3.61197 | 3.61223 |

| Tokenizer | Attention | Output gain over input | Input gain over tied | Input cost vs. untied |
|---|---|---:|---:|---:|
| word-boundary | dot | -0.10083 [-0.10702, -0.09216] | +0.09787 [+0.08524, +0.10558] | +0.02386 [+0.01607, +0.03083] |
| word-boundary | radial | -0.09848 [-0.10316, -0.09337] | +0.10277 [+0.09282, +0.11514] | +0.01517 [-0.00480, +0.02844] |
| byte-stream | dot | -0.00026 [-0.00040, -0.00011] | +0.00002 [+0.00001, +0.00002] | +0.00060 [+0.00050, +0.00070] |
| byte-stream | radial | -0.00026 [-0.00041, -0.00009] | +0.00002 [+0.00001, +0.00002] | +0.00061 [+0.00049, +0.00074] |

| Tokenizer | Attention | Input removal cost | Output removal cost |
|---|---|---:|---:|
| word-boundary | dot | +0.13284 [+0.09519, +0.16803] | -0.00343 [-0.00907, +0.00042] |
| word-boundary | radial | +0.13348 [+0.09878, +0.16782] | -0.00107 [-0.00704, +0.00353] |
| byte-stream | dot | +0.00002 [+0.00001, +0.00002] | +0.00154 [+0.00093, +0.00241] |
| byte-stream | radial | +0.00002 [+0.00001, +0.00002] | +0.00153 [+0.00091, +0.00242] |

## Two-source decisions

The original screen favors output placement. The supplementary screen favors input placement and was frozen after development results and before rank-eight held scoring. Each uses its own simultaneous bounds over paired source groups and seeds.

| Configuration | Output placement win | Output compact replacement | Input placement win | Input compact replacement |
|---|---|---|---|---|
| byte-stream/dot | Miss | Miss | Miss | Miss |
| byte-stream/radial | Miss | Miss | Miss | Miss |
| word-boundary/dot | Miss | Miss | Pass | Miss |
| word-boundary/radial | Miss | Miss | Pass | Miss |

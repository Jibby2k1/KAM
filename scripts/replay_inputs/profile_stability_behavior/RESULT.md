# Earlier connection settling adds little to the later answer forecast

Adding earlier connection settling reduces held answer-margin prediction error by **0.57%** on 148 unlinked 2Wiki families, with a paired 95% interval of **−0.28% to +1.44%**. The interval excludes the registered **+2%** gain under the fixed prediction and interval model. The point change is positive in two of the three fixed fits. The added feature also misses the proximal shortlist and letter-preference screens. [Frozen prediction test](PROSPECT.md) · [Exact aggregate](profile-stability-behavior.safe.json)

| Change from update 192 to 256 | Base MSE | Augmented MSE | Held MSE reduction [95% interval] |
| --- | ---: | ---: | ---: |
| Worst of two gold-oriented answer margins | 0.01316249 | 0.01308723 | +0.572% [−0.282%, +1.439%] |
| Gold minus matched-null shortlist hit rate | 0.00072072 | 0.00072300 | −0.317% [−1.134%, +0.499%] |
| Absolute answer-letter preference | 0.00763099 | 0.00762859 | +0.031% [−0.060%, +0.123%] |
| Signed answer-letter preference, descriptive | 0.00752931 | 0.00752932 | −0.0002% [−0.0387%, +0.0382%] |

[Figure](../../../docs/demo/media/profile-stability-behavior.png) · [Vector PDF](../../../docs/demo/media/profile-stability-behavior.pdf) · [Plot source](plot_profile_behavior.py)

Both ridge models fit on 138 HotpotQA development families. The baseline uses earlier mirrored margins, letter preference, evidence rank, physical top-four incidence, prompt widths and raw distance settling. The augmented model adds one scalar measuring the earlier reduction in pairwise connection-threshold drift. The relative error effect on the primary target is +0.136%, +1.700% and −0.145% across the fixed fits, with −0.293% for linear and +1.339% for SiLU descriptively. The primary result sits within the descriptive 95% correspondence reference of **−0.364% to +1.349%**, with median **+0.493%**.

The result bounds the contribution of this feature to a fixed cross-corpus forecast. It uses the existing folds and earlier gold annotations. Whole-family intervals condition on the feature graph and both locked prediction functions. The separate residual permutation assumes exchangeability within fixed difficulty bands. This analysis evaluates incremental prediction, and the independent Natural Questions intervention tests evidence use directly. [Execution and feature definitions](EXECUTION.md) · [Connected-group geometry](../profile_component_stability/RESULT.md) · [Fresh causal protocol](../nq_source_span_confirm/PROTOCOL.md)

HiPerGator CPU jobs **54159725** and **54159726** issued development and early held features. CPU **54160039** froze the two prediction functions before held targets were opened in **54160622**. Final grade **54160842** completed in **1 second**. The 2Wiki folds contain 74 families each. All phases ran on UF-DSI CPU and opened 256 targets only after the fit lock. The released aggregate SHA-256 is `e5dc55b91c01937c3e2c36137adb52cd18fd44259e2941fdc50907550fc1bf50`.

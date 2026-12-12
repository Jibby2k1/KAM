# Why changing confidence cannot rescue most four-view decisions

[Training pilot](../supervision/REPORT.md) · [Six edits](../binding/README.md) · [Loss identity](SUPERVISION.md) · [Optimal correction](CEILING.md) · [Geometry measurements](geometry.json)

**Even a separate, perfectly chosen preference shift for each quartet almost never fixed the answer.** The stronger control asks whether a better decision boundary could separate the two views favoring V from the two favoring W. It sees all four scores and can choose a different boundary for every prefix. A deployed decoder does not have this information.

![Four response components in the supervised dot decoder and the maximum number of complete Web quartets that any shared intercept could recover.](preference.png)

## The shortest derivation

Let z be the logit gap V minus W. The original and double edit must favor V. The cue and value edits must favor W. Call the smaller of the first two V scores P and the larger of the W scores N. With the same additive correction b on all four scores the weakest signed margin is

$$m(b)=\min(P+b,-N-b).$$

A larger b helps one side and hurts the other. Set them equal. The best margin is $(P-N)/2$. When P is at most N, there is no place to put the separating line. Any common positive rescaling preserves this ordering. This ceiling also covers a threshold on the gap. It leaves open corrections that use different information on different edits.

Write the four scores in orthogonal coordinates. The first is the shared preference. The others measure the effect of swapping the value (v), swapping the cue (c), and doing both in combination (D). The best worst-case margin equals

$$D-\max(|v|,|c|).$$

A large positive interaction in isolation can therefore be insufficient. The [calculation](geometry.py) verifies both expressions row by row and checks that the four squared components sum to the mean squared gap. No dimensional projection is needed.

## What happened in the direct-supervision pilot?

Counts are over seed and row combinations for the directly trained arms. Two seeds share the evaluation rows. The last two columns ask about strict positive margins on the original logit scale. A tiny apparent success can be sensitive to floating-point noise.

| Panel | Query | Bare complete | Best possible with a shift | Best margin above 0.00001 | Above 0.001 |
|---|---|---:|---:|---:|---:|
| Web | Dot | 0 / 1,622 | 1 | 0 | 0 |
| Web | SiLU | 0 / 1,622 | 0 | 0 | 0 |
| JOSS | Dot | 0 / 3,252 | 0 | 0 | 0 |
| JOSS | SiLU | 0 / 3,252 | 2 | 1 | 0 |
| Supervised examples | Dot | 0 / 16,384 | 17 | 14 | 2 |
| Supervised examples | SiLU | 0 / 16,384 | 19 | 15 | 0 |

On Web the ordinary dot decoder had a shared preference of 3.213 log odds in root mean square, averaged across the two fits. Direct labels lowered it to 1.850. The interaction magnitude moved from 0.000898 to 0.000810. The nearby sham gave 1.847 and 0.000951. The plotted quantities are sizes, so they cannot tell whether a response points in the right direction. The signed comparisons and paired intervals are in the [training results](../supervision/REPORT.md).

## What the loss rewards

For a required sign s, the pair loss has two terms. The first is smallest when the two candidates have equal logits. The second rewards a large signed gap. On averaging the four views the signed term is exactly −D/2. Even when D remains zero, uniformly shrinking nonzero gaps improves this loss. The observed reduction in the auxiliary loss came almost entirely from reducing gap size.

This [post hoc analysis](PLAN.md) characterizes four output scores in the tested two-seed models. No representation inside a layer was measured. The bound cannot rule out a different architecture, a cue-dependent readout, or success at a larger budget. The original score arrays are private. The [figure](plot.py) uses released aggregates.

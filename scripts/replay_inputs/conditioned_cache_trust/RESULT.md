# Learning when to trust the cache

A cache predicts a byte by finding matching prefixes earlier in a document. Prior work used the same learned local counts and lexical cache with a fixed Bayesian rule for changing trust. Here we asked whether the rule improves when it also sees the cache's maximum suffix match, candidate count, and agreement among candidate continuations. The predicted trust is the only component that changes. All gates predict the next byte with the same local and cache-heavy distributions and the same initial trust.

The [locked protocol](PROTOCOL.md) fits the new gates on 65,536 OpenStax development targets and evaluates on 48 case-disjoint Supreme Court opinions, 24 from each term. The data include ordinary prose and citation conventions, plus some text-extraction noise. The source receipt records exactly which documents and byte windows were used. The selectors use document identities only. The held terms share a publisher, and the bootstrap measures case-to-case uncertainty within each term. [2023 court index](https://www.supremecourt.gov/opinions/slipopinion/23) · [2024 court index](https://www.supremecourt.gov/opinions/slipopinion/24) · [Source receipt](source-receipt.json)

## Held prediction

| Arm | 2023 term, 196,608 bytes | 2024 term, 186,368 bytes |
| --- | ---: | ---: |
| Previous discounted trace | 1.51207 | 1.54107 |
| Frozen Bayesian transition | 1.49856 | 1.52868 |
| Learned constant transition | 1.50105 | 1.53112 |
| Conditioned Bayesian transition | 1.49852 | 1.52880 |
| Conditioned with rotated features | 1.50206 | 1.53206 |
| Matched log-odds recurrence | **1.49547** | **1.52547** |

Losses are nats per byte, averaged over three paired count exposures. The conditioned transition's gains over frozen Bayes are **+0.00004 [−0.00024, +0.00031]** and **−0.00012 [−0.00039, +0.00013]**. It beats the learned constant transition by **+0.00253 [0.00234, 0.00273]** and **+0.00232 [0.00215, 0.00247]**. The prespecified two-control 0.005 criterion fails. The matched recurrence has the lowest held loss, improving on the conditioned transition by **0.00305 [0.00229, 0.00386]** and **0.00333 [0.00266, 0.00399]**. The latter are comparative observations under the same exposures and expert predictions. The advance rule was registered for the conditioned transition. [Full paired summary](summary.json)

Rotating the context signals within each window while leaving expert evidence in place costs **0.00354** and **0.00326** nats per byte. The rotation is a diagnostic with preserved window-level feature marginals. In low-agreement positions the conditioner has a mean switch rate near 21% and predictive trust near 18%. In high-agreement positions those means are approximately 13% and 46%. These last numbers describe different groups of positions. The rotation isolates signal alignment while changing all three covariates together. Learning the signals helped recover the loss caused by learning the constant on textbook development, leaving little net change versus the frozen rule.

![Optimization trajectories, paired held contrasts and predicted trust by cache agreement](../../../docs/demo/media/conditioned-cache-trust.png)

## Two ways to forget

Let $q$ be the posterior probability of trusting the cache-heavy expert after seeing the previous byte. The model uses $p=(1-r)q+rd$ for the next prediction. The learned switch rate $r$ controls how far to move and the learned destination $d$ controls where. A rate of 20% and destination of 15% move a posterior of 50% down to 43%. At a rate of 10% and destination of 30%, the same posterior becomes 48%. The adaptive gates share parameter counts and the same three prefix-only inputs.

Each conditioned Bayesian step is a [positive transition in log-odds space](../gutenberg_bayes_switch/RESULT.md#why-trust-forgets-its-starting-point), with entry $a=rd$ and exit $b=r(1-d)$. With $rin[0.02,0.70]$ and $din[0.02,0.98]$, $B=sqrt{ab}ge 0.0028$ and $A=sqrt{(1-a)(1-b)}le1$. Consequently its one-step contraction coefficient is no more than $(1-0.0028)/(1+0.0028)$, about **0.9944**, for any common evidence and any input within those bounds. The actual largest coefficient on the held tapes is **0.9162**. Identical evidence and features are essential here because they give the compared histories the same transition. Stress replay from 1% and 99% trust stayed within every local bound, with a largest observed gap of **0.00000135** log-odds units after 64 bytes.

The matched recurrence instead scales and shifts the posterior **log odds** directly. In this space, common evidence translates both histories equally, and a shared affine transformation multiplies their gap by its scale. The recurrent architecture can express scales above one. A post hoc audit of the fitted coefficients gives a worst-case scale under **0.899** across the entire normalized feature cube, using the intercept plus the sum of positive coefficient contributions. The lower held loss can coexist with contraction. The two families apply contraction in different ways, and this experiment does not isolate which difference explains the gain. [Coefficient audit](geometry-audit.json)

[Lean](ConditionedSwitch.lean) checks positivity and the determinant condition, the floor on $ab$, the contraction ceiling, affine gap scaling, a bound on an affine cube term, and the identity that coincident experts give the same one-byte probability for any trust. The calculus and shared-evidence theorem are supplied by the preceding fixed-switch derivation. The [axiom receipt](lean-verification.txt) lists standard dependencies and contains no `sorryAx`. Neither gate corresponds to a learned neural expert or a pretraining improvement at this stage.

## Reproduce

Build and retain all prepared OpenStax and Gutenberg tapes using the [OpenStax replay](../openstax_bayes_switch/RESULT.md#reproduce) and [Gutenberg replay](../gutenberg_bayes_switch/RESULT.md#reproduce). Use Python with NumPy, SciPy, PyTorch, Matplotlib and pypdf 6.4.2. Save the two official index HTML files as `index-23.html` and `index-24.html` under `$run/raw`. Copy the registered protocol to `$run/PROTOCOL.md`. The official index and PDF versions can change, so compare the downloaded bytes to the identities in the published receipt before replaying.

```sh
bundle=scripts/replay_inputs/conditioned_cache_trust
export PYTHONPATH="$PWD:$PWD/scripts/replay_inputs/openstax_bayes_switch:$PWD/scripts/replay_inputs/openstax_recurrent_cache:$PWD/scripts/replay_inputs/gutenberg_bayes_switch"
python "$bundle/capture.py" "$run/raw" > "$run/raw/downloads"
while read -r name url; do curl -fLsS "$url" -o "$run/raw/$name.pdf" || exit 1; done < "$run/raw/downloads"
python "$bundle/prepare_opinions.py" "$run" "$original_openstax" "$new_openstax" "$gutenberg"
for seed in 881431 881449 881461; do
  python "$bundle/experiment.py" fit "$run" "$original_openstax" "$new_openstax/fit-seal.json" --seed "$seed"
done
python "$bundle/experiment.py" seal "$run" "$original_openstax" "$new_openstax/fit-seal.json"
for seed in 881431 881449 881461; do
  python "$bundle/experiment.py" score "$run" "$original_openstax" "$new_openstax/fit-seal.json" --seed "$seed"
done
python "$bundle/experiment.py" summary "$run" "$original_openstax" "$new_openstax/fit-seal.json"
python "$bundle/geometry_audit.py" "$run"
python "$bundle/plot.py" "$run" /tmp/conditioned-cache-trust.png
```

Independent autodiff agrees with the explicit reverse scan within 9e-16 on controlled fixtures. Across all starts and seeds the largest final projected gradient is below 1.9e-7. The tape builder checks 480 brute-force cases including future-suffix edits. An unnormalized two-state forward likelihood agrees within 1.4e-12 nats per window on 102 held windows. An additional CPU fit and scoring replay reproduced fitted and held JSON, the fit seal, and the summary byte for byte. The development curves plot the penalized objective from each arm's own initialization. The run used CPU and shares the original frozen count/cache experts across every arm.

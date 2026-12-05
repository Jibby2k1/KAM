# A recurrent control learns faster in the small switching-source pilot

A from-scratch GRU predicts held switching sequences better than the widened dot and KAM decoders at the same target exposure and approximately the same parameter count. The GRU’s expected loss is **0.0144 nats/token lower** than dot on fresh length-48 sequences and **0.0681 lower** on longer length-96 sequences drawn from a sharper transition prior. All three paired fits favor the GRU in both comparisons. This is generated next-token pretraining with a known stochastic source. The results leave the natural-text architecture comparison open.

![Matched next-token learning curves and actual state paths for one held episode](../../../docs/demo/media/recurrent-pretraining-pilot.png)

## What was held fixed

Each model sees the same **73,728 next-token training targets** in each fit. The sequence consists of symbols from an eight-state Markov process. In three-quarters of episodes a second transition table takes over at an unknown time. The held and shifted cohorts each contain 96 independent episodes. Training uses sampled next tokens only. The exact prefix-only Bayesian mixture and known active transition table are used for evaluation. The longer shifted panel changes length, concentration, and switch schedule jointly.

| Learner | Parameters | Fresh sampled NLL | Fresh expected NLL | Shifted expected NLL |
| --- | ---: | ---: | ---: | ---: |
| Widened dot | 23,884 | 2.07318 | 2.07377 | 2.05099 |
| KAM learned bank | 23,842 | 2.07409 | 2.07420 | 2.05162 |
| GRU | 23,800 | 2.05949 | 2.05934 | 1.98289 |
| Prefix-only Bayesian reference | — | — | 1.93884 | 1.46854 |

Loss is in nats per target token. Parameters are within 0.36%; actual compute is separate. Expected NLL uses the generating next-token distribution to reduce evaluation noise. The paired 95% intervals, resampling whole episodes with the three fits fixed, are **[−0.01929, −0.00993]** for GRU minus widened dot on the fresh panel and **[−0.08211, −0.05516]** on shift. KAM-minus-dot intervals span zero on both panels. The Bayesian comparator has the correct model family and can update sufficient statistics exactly. The large shifted loss gap limits what any learner can claim about adapting to the hidden rule.

## What the state picture shows

The selected sequence actually switches at transition 24. Its three paths come from the frozen state at the last training checkpoint in the first paired fit. The projection for each model was fit to that model’s states on a separate calibration panel. It retains **40.8%** of dot, **42.4%** of KAM and **48.3%** of GRU calibration-state variance. The color comes from the exact Bayesian posterior conditioned on the visible prefix. These images show how the observed state moves. A crossing or cluster in two coordinates can arise from projection, and the color shows the Bayesian reference rather than the model’s own inferred switch probability. [Interactive state timeline](https://www.raulv.dev/KAM/research-archive.html#pretraining)

Resetting the GRU at the halfway point adds **0.00196** expected nats/token averaged over the remaining suffix, with positive point estimates in all three fits. This removes earlier context from that GRU’s recurrence. A small mean suffix effect is compatible with a short-lived influence. The comparison has no matched sham for the reset and does not establish that the GRU learned the sufficient statistic for the switch.

## Reproduce

Run from the repository root with Python, NumPy and PyTorch:

    mkdir -p /tmp/kam-pilot
    PYTHONPATH=. python scripts/replay_inputs/recurrent_pretraining_pilot/run.py /tmp/kam-pilot/results.json
    python scripts/replay_inputs/recurrent_pretraining_pilot/plot.py /tmp/kam-pilot/results.json /tmp/kam-pilot/figure

Two separate runs reproduced all numerical results and projected coordinates exactly after excluding wall time. [Result data and source fingerprints](results.safe.json) · [Existing switching source](../../../kam/data/markov_switching.py) · [Vector figure](../../../docs/demo/media/recurrent-pretraining-pilot.pdf)

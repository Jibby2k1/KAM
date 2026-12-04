# Exact copy counts change how quickly a sparse reader learns

A reader that counts each exact source once achieves **100.00%** strict accuracy after **16** updates. Ordinary physical top-four achieves **42.33%**, and a grouped reader that keeps each source's total copy mass achieves **0.00%**. Both controls reach **100.00%** by update **256**. The registered terminal comparison therefore closes with **0.00 points**, simultaneous 95% bootstrap intervals **[0.00, 0.00]** against both controls, and zero positive terminal fits. These intervals condition on the observed families and 12 fixed fits. The early trajectory is a secondary result. [Frozen protocol](PROTOCOL.md) · [Exact aggregate](held.safe.json)

![Early learning, prediction differences at equal scores, and the cost of grouping the wrong sources](../../../docs/demo/media/distinct-source-topk.png)

[Download the vector figure](../../../docs/demo/media/distinct-source-topk.pdf) · [Reproduce the figure](plot_distinct_source_topk.py)

## Matched learning curves

All arms use one 144-parameter dot score with the same initialization and training bank per fit. Each point uses 1,024 independent generated families per fit. A family is correct only if both physical orders are correct, both when the target has nine copies and when the foil has nine. Training independently assigns two or three copies to most source groups without favoring the target. The held layouts keep the query, keys, payloads, source identities and budget unchanged while moving the copies.

| Updates | Physical top four | Distinct sources, sum mass | Distinct sources, mean mass |
| ---: | ---: | ---: | ---: |
| 0 | 4.23% | 0.00% | 9.13% |
| 16 | 42.33% | 0.00% | 100.00% |
| 64 | 100.00% | 92.03% | 100.00% |
| 256 | 100.00% | 100.00% | 100.00% |

On the independent training-count evaluation, all three also reach 100% by the final checkpoint and satisfy the registered noninferiority check. The count-only control scores 0% on the paired test. The exact two-cue address oracle scores 100%. Reading frozen identity scores with the three policies gives 50.37%, 0.00%, and 100.00%, respectively. At update 16 a direct swap to mean grouping on the already-trained physical scorer gives **99.04%**, using the same learned weights. This reroute indicates that the early physical weights usually already rank the target well enough for a count-neutral read. [Held measures](topk_metrics.py)

## What changes even when all answers agree

The fixed-support mechanism explains a specific early failure. At update 16, the foil is already below the target but wins with three copies and a target margin below $\log 3$ in **50.84%** of foil-heavy cases. In another **0.42%**, all four selected slots are copies of the higher-scoring foil and the local score-to-write derivative is zero. These disjoint events certify at least **51.26%** foil-heavy error from the two mechanisms at this checkpoint. By update 64 neither failure event occurs on the held panel. The grouped policies select four distinct one-hot values, with affine rank three on this panel. At update 16 the ordinary physical route selects about **2.50** distinct groups on average in the foil-heavy layout. Its fixed-support affine rank is zero or one in **51.29%** of those tested views. [Worked derivation](formal/DERIVATION.md)

Final predictions can still respond to counts through their probabilities. In the terminal model, changing only the copy inventory gives mean paired predictive KL of **0.01183** nats for the physical reader and **0.07228** for sum grouping, measured from target-heavy to foil-heavy. Mean grouping gives **exactly zero**. Its output invariance also holds when rerouting either matched control's frozen weights through the same count-neutral read. When the experiment instead gives the target and a genuine different foil the same coarse document ID, mean grouping loses that guarantee. Its mean squared change in the eight prediction logits rises from zero to **1.1813**. Independent equal-payload sources retain separate identities. At update 256 both can occupy selected slots in **100%** of the grouped cases and **66.02%** of the physical cases.

Using the same saved AdamW state at update 64, the two copy inventories produce identical parameter updates for mean grouping in **12 of 12 fits**. The average distance between the two actual steps is **0.01719** for physical top-four and **0.07299** for sum grouping. The corresponding average difference in next-step loss on a third, distinct singleton bank is **+0.000279**, **+0.000490**, and zero nats. This is a within-task local replay. The separately measured zero-current-gradient step preserves momentum and weight decay in all arms. The full aggregate includes score-to-write singular values and predictive Fisher along one paired score direction, holding the selected route fixed. Those quantities describe local response and the selected payloads alongside the actual finite reroutes.

This experiment establishes a structural source of learning sensitivity in a matched sparse read under exact, known clone identities. Both linear and nonlinear scorers could use the correction. A native study requires evidence that real legal memory positions repeat the effective key and value and share verified provenance. The generated accuracy result supplies no terminal advantage on this benchmark.

## Reproduction

Run the fixture and fitting phases on CPU with Python 3.11.18, PyTorch 2.10.0, and NumPy 2.4.6. The driver uses one Torch thread and deterministic algorithms. The three phases require new output paths, and the grade authenticates all 144 checkpoint files including 36 actual age-64 optimizer states before opening held generators.

```sh
python -B -W error run_trial.py --protocol PROTOCOL.md development --out development-replay.safe.json
python -B -W error run_trial.py --protocol PROTOCOL.md fit --out fresh-fit \
  --development-receipt development.safe.json \
  --development-sha256 54d6c896e6141cf62d32f1234c7db6364b88a8046f170f7c5ca49ea15e4d5cc0
python -B -W error run_trial.py --protocol PROTOCOL.md grade --fit-dir fresh-fit \
  --fit-lock-sha256 <printed-fit-lock-sha256> --out fresh-held.safe.json
```

A second full CPU reproduction yields byte-identical development, fit-lock and held aggregate receipts. The recorded fit lock SHA-256 is `3487cf2e470bcf7d9551f3c7eadb3576239eba238fe6b33a62e110d930d18b55`. The released aggregate SHA-256 is `04c63690d88d1738eaefc5f0113e526ea304f69e811f6aa5d43e0140b6e41d06`. [Training and held driver](run_trial.py) · [Generated checks](fixture_topk.py)

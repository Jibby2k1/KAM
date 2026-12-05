# A gated word cache lowers loss on ordinary WikiText bytes

The older-word cache survives an all-byte test. On **262,144 unselected bytes from 128 fresh WikiText articles**, a small cache gate reduces loss by **0.00573 [0.00466, 0.00683] nats per byte** against the same five-byte count model. The point estimate clears the registered +0.005 threshold, and the article-paired interval excludes zero. Rotating the cache's proposed letters while preserving the same gate and proposal counts worsens loss by **0.02014 [0.01814, 0.02216]** against the real cache. The independently frozen publisher test is in the same direction. [Registered design](PROTOCOL.md) · [All-byte comparison and contribution figure](../../../../docs/demo/media/wiki-ordinary-cache.png)

| NLL per ordinary byte ↓ | Fresh articles | Publisher test |
| --- | ---: | ---: |
| Five-byte counts | 1.35876 | 1.35917 |
| Same counts and cache with best constant weight | 1.35752 | 1.35708 |
| Same counts and cache with context gate | **1.35303** | **1.35139** |
| Same gate with proposed letters rotated | 1.37317 | 1.37536 |

The selected constant cache weight was 0.03125. The gate selected one weight per broad prefix state. It sees the length of the current partial word and how many different next bytes are proposed by the dictionary of older words. It assigns weight zero in the populous classes at the start of a word, and a larger weight when a longer partial word narrows the matches. All weights are set on the validation articles. The ordinary five-byte baseline uses the original 16,777,216 training labels, and the gate fits on 393,216 publisher validation bytes. All held bytes in the selected windows count, including punctuation and spaces. The fresh article components exclude the earlier repeated-word cohort and the recorded prior roles. These tests use WikiText content on both sides of the source split.

On the fresh cohort the literal proposal contains the target on **4.48%** of bytes. These bytes contribute about **+9.47 millinats per all scored bytes**, before the **−3.73** charge from the **18.48%** where the cache is active and misses. The remaining **77.04%** receive the base prediction. These post hoc labels use the target only to report the decomposition. Nonletter targets lose **0.00346 nats per target byte**, largely where the predictor still expects the partial word to continue. A gain on all bytes requires the useful predictions to pay for these errors. Both reported article intervals resample the held articles and hold the fitted reference and gate fixed.

## Mathematical interpretation

For the observed byte let $p>0$ be its base probability, $q\ge0$ its cache probability, and $w\in[0,1)$ the cache weight. The excess loss is

$$
\Delta = \log p - \log\big((1-w)p+wq\big).
$$

Its exact upper bound is $-\log(1-w)$. If the cache gives the correct byte zero mass, that bound is attained. Its tangent bound at zero is $\Delta\ge w(1-q/p)$, by $\log x\le x-1$. A family of byte targets with average $q/p\le1$ cannot benefit from any single fixed nonnegative cache weight under its specified law. The bound puts conditions on when a shared cache weight can improve the risk. [Lean statements](CacheMixture.lean) · [Compiler and axiom audit](lean-verification.txt)

HiPerGator CPU job **54313811** completed with exit 0:0. The training exposure, source attestations, validation weights, article-level loss sums and intervals are in the [numeric receipt](ordinary-cache.safe.json). Run `python plot_ordinary.py ordinary-cache.safe.json figure.png` to audit the totals and regenerate the image. These results describe literal word memory and a learned calibration table on top of a deterministic predictor.

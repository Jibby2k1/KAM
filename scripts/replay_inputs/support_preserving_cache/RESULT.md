# A cache can preserve the base predictor on misses

Learning how to mix a distant lexical cache still improves prediction when the base is a strong seven-byte count model. A support-preserving read eliminates the fallback penalty by construction and retains substantial aggregate gains. Unrestricted mixing remains stronger overall on both held publishers.

## Fresh held results

Every arm scored 32,768 bytes from eight new Gutenberg books and 32,768 bytes from eight new U.S. Senate issues. All use the same frozen count distribution and width-24 cache. Controller fitting, scalar calibration, and held evaluation use disjoint documents. The exact overlap scan checked 101,339,217 offsets in prior windows and excluded candidate blocks containing any matching 128-byte context. It flagged 1,378 exact query contexts before selection. The held conclusions use these sixteen independent source units. [Registered design](PROTOCOL.md) · [External source and overlap receipt](external-receipt.json)

| Method | Senate NLL | Gutenberg NLL |
| --- | ---: | ---: |
| Frozen count | 2.2044 | 2.6469 |
| Unrestricted scalar, fixed vote | 1.7386 | 2.2459 |
| Unrestricted additive, fixed vote | 1.6098 | 2.2310 |
| Unrestricted additive, learned vote | 1.5962 | 2.2484 |
| Unrestricted product, learned vote | 1.5938 | 2.2464 |
| Support-preserving scalar, fixed vote | 1.8937 | 2.3348 |
| Support-preserving additive, fixed vote | 1.7927 | 2.3217 |
| Support-preserving additive, learned vote | 1.7746 | 2.3266 |
| Support-preserving product, learned vote | 1.7698 | 2.3228 |

The support-preserving additive gate with learned record weights meets its two registered gains. It saves **0.4298 [0.3770, 0.4921]** nats/byte in the Senate and **0.3203 [0.2967, 0.3432]** in books versus the count base. Against the stronger scalar under the same constraint, it saves **0.1191 [0.1044, 0.1354]** and **0.0081 [0.0010, 0.0140]**. Whole-source resampling pairs the same targets and fit seeds. The unrestricted additive with learned ranking beats the scalar in the Senate, while the books interval spans zero. In books, the unrestricted additive with fixed record weights scores better than the learned-rank counterpart.

The registered comparison with the unrestricted architecture fails. Keeping the fallback exact saves **0.2229 nats per active miss** in the Senate and **0.1842** in books, compared with the unrestricted additive and learned ranker. It gives up **0.2684** and **0.1516** nats per supported byte, respectively. Aggregate held loss is consequently higher by **0.1784 [0.1397, 0.2304]** in the Senate and **0.0782 [0.0707, 0.0865]** in books. Both primary preservation arms assign exactly the same probability as the count model to every missed byte across all three fitted repeats.

Adding the two nested product terms improves the support-preserving learned ranker by **0.00473** in the Senate and **0.00382** in books. This is a small, specific positive interaction result after giving both variants the same additive variables. The coefficients are two extra features, so the comparison fixes feature access rather than parameter count. With fixed record weights, product does not lower book loss. [Complete held metrics and checkpoint selection](result.json)

## The correct distant values matter

Moving a matched dose of probability away from distant records that name the actual byte raises loss for the preserving controller by **0.1664 [0.1502, 0.1843]** nats on **16,923** edited Senate bytes and **0.2626 [0.2459, 0.2786]** on **18,276** edited book bytes. The edit stays inside the original support and freezes the gate and the base predictor. Moving the same amount between two distinct wrong bytes is a null sham, and restoration reproduces the original outcome to the registered tolerance. The scope is value use inside a fixed bank.

## Where unrestricted mixing gets its extra gain

The base underestimates the probability that the answer appears anywhere in the bank. In the Senate it gives the candidate set **67.5%** average probability, and the answer is in the set **81.5%** of the time. Unrestricted mixing raises mean set probability to **77.6%**. The values for books are **70.4%**, **77.9%**, and **75.7%**, respectively.

The probability decomposition locates almost all of the difference between controllers in this set-membership term. Within the set, unrestricted and preserving reads save **0.4304 and 0.4298** nats/byte in the Senate, and **0.3196 and 0.3203** in books. Changing the set's overall probability adds **0.1778** and **0.0789** nats/byte to the unrestricted reads. Membership loss improves on average and still increases when a cache misses. The figure shows changes in membership calibration across fixed bins. [Decomposition protocol](MEMBERSHIP_PROTOCOL.md) · [Decomposition and intervals](run/membership.json)

![Held cache gains with exact miss preservation, the membership versus ranking contribution, and calibration curves.](../../../docs/demo/media/strong-cache-tradeoff.png)


## What this changes

A cache can improve a strong, fixed count predictor without taking probability from the answer when the bank has missed it. Unrestricted mixing pays that penalty to gain more on support. The finite proof verifies nonnegativity, normalization, exact fallback, and the log-score decomposition. The experiment addresses output probability allocation after count-model training. Learned address construction and compute-matched end-to-end pretraining remain separate questions. [Worked derivation](METHODS.md) · [Lean verification](lean-verification.txt) · [Reproduction](REPRODUCTION.md)

# A forecast can win while its strongest prediction fails

[Move the constant forecast](https://www.raulv.dev/KAM/results.html#space-forecast)

This is a binary calculation from the same token arrays used in the [local training experiment](../local-training/). It is separate from the neural scores. A space means the single token encoding one ASCII space, ID 32. Tokens containing a space alongside other bytes do not count.

## Four counts determine the rule

Among 614,400 training targets, 80,008 are spaces. We compare the constant probability 80,008/614,400 with the probability estimated separately after each previous token type.

| Previous token | Next is other | Next is space | Estimated probability of space |
|---|---:|---:|---:|
| Other | 520,997 | 13,403 | 2.51% |
| Space | 13,395 | 66,605 | 83.26% |

On abstracts the previous token is a space 230 times. The next token is a space on zero of those occasions. For that subset the conditional forecast loses. Most of the time the previous token is something else, and 2.51% is much closer to the observed space frequency than 13.02%. This is why a score improvement alone can mislead us about which association survived.

| Sample | Gain after other | Gain after space | Total vs training constant | Total vs sample constant |
|---|---:|---:|---:|---:|
| Training | 60.84 | 165.20 | 226.04 | 226.04 |
| Abstracts | 102.75 | −9.87 | 92.88 | −21.14 |
| Kubernetes | 103.99 | −8.90 | 95.09 | −21.10 |

All numbers are millinats per target. The first two columns are contributions using the entire sample as denominator. The last column uses the sample's own space frequency in hindsight. It diagnoses base-rate error and is unavailable as a prior forecast on a new sample. No claim of population independence or full-language-model performance follows.

## Why the comparison changes sign

For a target distribution P, let A be the previous space flag and B the next one. Compare a fixed forecast q for B to a conditional rule r given A. Write CE for mean negative log probability. Add and subtract the two empirical entropies.

    CE(P_B,q) = H(B) + KL(P_B ‖ q)
    E_A CE(P_{B|A}, r_A) = H(B|A) + E_A KL(P_{B|A} ‖ r_A)

Subtracting gives the exact log-loss saving

    I(A;B) + KL(P_B ‖ q) − E_A KL(P_{B|A} ‖ r_A).

For abstracts the three terms are 0.037 + 114.016 − 21.175 millinats. Almost none of the apparent win comes from predictive information in the previous flag on that sample. The training mixture has 226.04 millinats of empirical mutual information. Within-source mutual information weighted by training positions is 149.23 millinats. These are distinct descriptive quantities. Their difference is not a causal estimate of a source effect.

[Lean proof](Transport.lean) and [axiom log](Transport.log) cover the algebraic identity and exactly when the gain exceeds mutual information. The probabilistic interpretation assumes normalized finite distributions and positive forecasts wherever the corresponding target has mass. The Lean sums use real log, including Lean's value at zero. For empirical entropy, a zero count contributes zero. The proof does not establish nonnegativity of KL, generalization or an estimate of the neural model's information use.

[Counts and metrics in nats](info.csv) were checked by recomputing individual token losses. All six sets of numbers agreed within 10⁻¹² nats. The three training components are ACL abstracts, Reuters and BillSum. Evaluation panels were previously opened. This diagnostic was motivated by an observed formatting pattern.

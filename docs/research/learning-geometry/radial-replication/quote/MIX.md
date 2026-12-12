# Can the model adapt using only the observed prefix?

Secondary analysis after defining the quote study, before collecting predictions. For each unedited network compare original p and output-adjusted q on every prefix. Both distributions are strictly positive. With δ equal to the change in log training frequencies, q(y) = p(y) exp(δ_y) / Z. The improvement in log loss is exactly δ_y − log Z. The average observed δ_y can be computed from label counts alone. Its difference from the realized gain recovers the average log normalization cost.

Initialize equal weights over the original and adjusted network. Update a weight by multiplying by the probability it assigned to the next observed label and then renormalize. Make the next prediction with that weighted mixture. At step t the weights are proportional to the two products of probabilities on the preceding t−1 observations by induction. The probability of the next label is the ratio of the sum of products after and before the observation. Multiplying the ratios telescopes to (P+Q)/2, where P and Q denote the two full sequence probabilities. Thus the total log loss is

    min(Lp,Lq) + log(2) − log(1 + exp(−|Lp−Lq|)).

Regret relative to the better whole-document predictor is in [0, log 2] for every label sequence. The maximum cost per target here is 4.621 millinats. Document losses suffice for this calculation. No best-expert selection from future labels is needed. These are algebraic results for the exact mixture. They do not bound regret relative to a switch at every step, or relative to retraining. No overhead claims.

Report the implied online score on every panel and verify the identity with a separate sequential CPU fixture. This comparison is exploratory. The earlier capitalization adaptation used the same mixture principle with a different expert.

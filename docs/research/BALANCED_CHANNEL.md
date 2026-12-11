# Can a model carry the right information and still answer incorrectly?

The same reader can distinguish two requests perfectly well and follow a misleading table. Ask for the earlier or the revised estimate of payroll growth. Swap the numbers under the two headings and ask again. The model still responds to the question. Which answer counts as right depends on whether we grade against the original records or the edited table.

[Watch the 32-second walkthrough](https://www.raulv.dev/KAM/media/evidence-direction.mp4) · [Drag the probabilities in the interactive proof](https://www.raulv.dev/KAM/balanced-channel.html) · [Research tree](RESEARCH_TREE.md)

## The smallest informative experiment

Choose either of two questions uniformly. The first calls for A and the second for B. Within each question, normalize the model's likelihoods of the two fixed strings to sum to one. Let $p$ and $q$ be the probabilities of sampling A in the first and second questions. Write $m=(p+q)/2$ for the marginal chance of A, $r=(1+p-q)/2$ for the probability of sampling the correct answer, and $h$ for binary entropy in bits. These definitions concern a sample from the conditional model. They differ from top-one accuracy and from the probability of generating the answer in open text.

Consider a model with $p=0.9$ and $q=0.1$. Its output conveys 0.531 bits about which question was asked. Exchanging $p$ and $q$ keeps that information fixed. The log score relative to a fair guess changes from **+0.848 to −2.322 bits**. A reliable reversal still tells us which question the model saw. A user reading the answer pays for the mistake.

### Two exact decompositions

Let $X$ be the question, $Y$ the sampled answer and $C$ the indicator of a correct answer. Given $Y$, knowing $C$ determines $X$ and vice versa. Therefore $H(X\mid Y)=H(C\mid Y)$, giving

$$
I(X;Y)=h(m)-\tfrac12[h(p)+h(q)]
=1-h(r)+I(C;Y).
$$

The floor $1-h(r)$ is sharp. For interior probabilities the gap vanishes exactly when $p=q$ or $p+q=1$. For the signed log score, the two correct probabilities are $r+(m-1/2)$ and $r-(m-1/2)$. Multiply them and take the log to obtain

$$
G=1+\tfrac12\log_2[p(1-q)]
=\log_2(2r)+\tfrac12\log_2\left(1-\left(\frac{m-1/2}{r}\right)^2\right).
$$

At fixed $r$, persistent bias toward one candidate costs at least $((m-1/2)/r)^2/(2\ln 2)$ bits. Equal correct probabilities attain the ceiling. Beating a fair guess requires $4p(1-q)>1$. The correct orientation $p>q$ is necessary and by itself insufficient. The [Lean derivation](BalancedChannel.lean) uses natural logarithms. Divide by $\ln 2$ for bits. [Axiom audit](BalancedChannel.audit)

## Payroll revisions

In the [BLS archive](https://www.bls.gov/bls/news-release/empsit.htm), the wording of the revision paragraphs offers an arithmetic shortcut. For all 55 extracted changes from 28 releases in July 2023–December 2025, adding the signed change to the previous value reconstructs the new one. We removed that shortcut by presenting the authentic values under two column headings, with no revision size or direction. The [BLS revision tables](https://www.bls.gov/web/empsit/cesnaicsrev.htm) describe these successive estimates.

Each retained release supplies two rows for different months. Change the queried row or swap an equal number of tokens in the unrelated row. Ask both queries in each layout. The first token implementation omitted a sign merged with a preceding space on four edits in one release. Those results are excluded. The corrected renderer encodes and checks the entire signed string. Of 28 releases, 25 allow the matched edits. Chronological selection with disjoint observation months retains **14 releases, 28 distinct months and 112 checked edited prompts**. All three endpoints use the same examples.

The native margin is the log likelihood of the requested number minus the alternative. The causal contrast is the sham margin minus the target-swap margin, in nats. Each of the eight conditions passes both prespecified margin tests with a mean above 0.25, a positive paired lower endpoint and positive effects at every endpoint seed.

| Attention | Query | First column | Native margin | Sham minus target-swap margin, 95% interval | Correct then flipped |
| --- | --- | --- | ---: | ---: | ---: |
| Protected | Earlier | Earlier | 2.970 | 3.946 [2.998, 4.911] | 34/42 |
| Protected | Earlier | Revised | 3.676 | 6.909 [6.260, 7.556] | 42/42 |
| Protected | Revised | Earlier | 2.962 | 6.132 [5.667, 6.595] | 42/42 |
| Protected | Revised | Revised | 2.417 | 5.111 [4.405, 5.883] | 41/42 |
| Flash | Earlier | Earlier | 3.013 | 4.058 [3.095, 5.040] | 34/42 |
| Flash | Earlier | Revised | 3.683 | 6.949 [6.302, 7.601] | 42/42 |
| Flash | Revised | Earlier | 2.963 | 6.122 [5.649, 6.604] | 42/42 |
| Flash | Revised | Revised | 2.405 | 5.138 [4.407, 5.936] | 41/42 |

The 42 presentations per row pair three checkpoints over 14 releases. They supply 14 sampling units. This controlled task tests the use of time labels under an explicit query. It leaves spontaneous report completion and unseen-year generalization open. [Corrected release-level aggregate](PAYROLL_VINTAGE_RESULTS.json)

### Same predictions, different truth conditions

For the Flash reader with the revised column first, fix A as the original earlier value. Compare the two queries on each table. The last two rows below use exactly the same distribution over the same numbers. Changing the scoring key changes the signed evaluation.

| Table | Scoring key | Information, bits | Log gain over guessing, bits |
| --- | --- | ---: | ---: |
| Original | Historical values | 0.632 [0.590, 0.676] | +0.858 [0.828, 0.885] |
| Swapped | Historical values | 0.664 [0.602, 0.721] | −3.662 [−4.039, −3.277] |
| Swapped | Displayed values | 0.664 [0.602, 0.721] | +0.879 [0.835, 0.914] |

The flip under a different scoring key is a mathematical identity. The empirical finding is that enough of the change follows the specific edit to give a large positive score for the displayed values and a large negative score for the original ones. Across both readers and layouts the original queries carry 0.622–0.632 bits. The edited-label gain ranges from +0.676 to +0.879 bits. This result offers no test of a reader's ability to detect a false record without a trusted external reference.

## A second question on basketball recaps

Here the two inputs are the original and edited tables, with the recap prefix fixed. The two candidates are a player's actual and previous point totals. The control swaps another player's row. On the same [48 opened games](SPORTSETT_TEMPORAL_EVIDENCE.md), the target edit is much easier to identify from a sampled number.

| Reader and first column | Target information | Sham information | Paired difference in bits |
| --- | ---: | ---: | ---: |
| Protected, current | 0.816 | 0.027 | 0.790 [0.735, 0.844] |
| Protected, previous | 0.849 | 0.018 | 0.831 [0.776, 0.878] |
| Flash, current | 0.831 | 0.030 | 0.801 [0.745, 0.855] |
| Flash, previous | 0.866 | 0.018 | 0.848 [0.793, 0.894] |

This analysis computes the nonlinear quantities within each example and endpoint before averaging. Paired percentile intervals use 5,000 draws of whole releases or whole connected game groups, keeping endpoints together. Including every displayed player's source game gives 41 groups. Intervals describe these cases for fixed readers. The additional information analysis reuses observed panels and is descriptive. Its two input definitions differ across sources. [All channel measures, bin counts and intervals](BALANCED_CHANNEL_RESULTS.json) · [Numerical checks](receiver_checks/README.md)

## Where in the model does the preference change?

![Effects of transplanting the whole swap residual, a shared direction, the number-pair direction and a control at four layers](../demo/number-direction.png)

At the final input token before the number, save the residual state with the native and swapped tables. Insert the difference $\Delta$ into the original run at one block. Then repeat with only its projection onto a unit vector $u$, or only the perpendicular remainder. Compare two choices of direction.

* The **shared direction** averages target-swap minus sham states on 24 fitting games, using the other column order. Its coefficient on each evaluation game comes from the actual donor.
* The **number-pair direction** normalizes $\gamma\odot(W_A-W_B)$, the difference of vocabulary output rows multiplied by final RMS normalization gains. Keep the same projected length for a signed coordinate permutation and a different, non-overlapping numerical pair from the fitting set.

The first split grouped current games with the queried player's prior game only. Two source games also occurred on the other team's side of held tables. The analysis here repeats the fit using all contributing teams. The 24 fitting games and 24 evaluation games now share zero source games. Four player identities and three ordered number pairs recur. The evaluation set has 20 connected groups.

| Block 24 | Full shift | Shared axis | Pair axis, paired 95% interval | Pair recovery | Loss of effect after removing pair axis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected, current first | 6.528 | 0.299 | 2.497 [2.214, 2.847] | 38.2% | 2.446 |
| Protected, previous first | 6.691 | 0.181 | 2.892 [2.502, 3.317] | 43.2% | 2.688 |
| Flash, current first | 6.709 | 0.267 | 2.586 [2.322, 2.914] | 38.5% | 2.592 |
| Flash, previous first | 6.901 | 0.135 | 3.042 [2.635, 3.494] | 44.1% | 2.806 |

The numbers measure the reduction in the original token's log odds against its competitor. Recovery divides mean shifts. The shared direction fails the original 50% rule at block 16, recovering only 3.5–7.7%. We selected block 24 for the follow-up because the initial scan showed a substantial full effect there. At that depth the number-pair direction beats both equal-norm controls by at least 2.48 nats in mean shift. Removing that projection also reduces the full effect. **It falls short of half in all four comparisons.** The shared projection at block 24 carries 1.95–4.57% of the mean effect. The individual projection magnitudes can differ. The full intervention and its parts need not add linearly through the remaining network.

By block 32 the pair recovers 99.4–100.1%. The output formula explains why. For a last residual $h$, the margin is proportional to $\langle\gamma\odot(W_A-W_B),h\rangle/\sqrt{\mathrm{mean}(h^2)+\epsilon}$. The projection preserves the change in its numerator exactly in real arithmetic. The denominator can still move. Late recovery alone is weak evidence about how the number was computed.

The [SQUALL intervention](SQUALL_SUBSPACE_TRANSFER.md) found much higher recovery with a fitted shared direction on a different task with a different contrast. The difference between tasks motivates separating answer identity from time role. This test uses donor states and known alternatives, so it gives no deployable correction or KAM advantage over dot attention. [All layers, seeds, controls and split checks](NUMERICAL_DIRECTION_RESULTS.json)

## After the projection is removed

[Keep or remove the rebuilt component at three later layers](RESIDUAL_TRANSPORT.md). The direct intermediate readout and the measured downstream effect differ substantially. [Explore all four settings](https://www.raulv.dev/KAM/receiver-rewrite.html)

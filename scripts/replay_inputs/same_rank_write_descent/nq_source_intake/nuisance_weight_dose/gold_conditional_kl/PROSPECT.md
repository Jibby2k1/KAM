# Locate the extra removed-view predictive KL

The registered fixed-dose Natural Questions evaluation found less absolute supplied-answer NLL disturbance under the protected direction, yet larger whole-distribution forward KL than the angular sham on both routes and signs. The same experiment missed its evidence-present noninferiority criterion. This repeated-role diagnostic identifies which parts of the predicted distribution account for that measured KL difference. [Completed finite evaluation](../EVALUATION_RESULT.md)

For each supplied answer token \(y\), let \(p\) be the routed stock prediction and \(q\) one of the six exact edits. The forward KL decomposes as
\[
D_{\rm KL}(p\|q)=
 D_{\rm KL}\bigl(\operatorname{Bern}(p_y)\|\operatorname{Bern}(q_y)\bigr)
 + (1-p_y)D_{\rm KL}\bigl(p(\cdot\mid \cdot\ne y)\|q(\cdot\mid \cdot\ne y)\bigr).
\]
The first term compares the probability of the supplied token with the probability of all the other tokens combined. The second term compares the relative distribution among the other tokens, weighted by the stock probability of that event. A three-choice example makes their independence concrete. Let \(p=(1/2,1/4,1/4)\), \(q=(1/2,3/8,1/8)\), and use the first token as gold. Gold NLL stays at log 2 and the first KL term is zero, while full KL is \(\log(4/3)/4>0\). [Lean chain rule and witness](formal/GoldConditionalKL.lean)

## Exact repeated-role comparison

Use only the 24 source articles from the accepted evaluation, both top-four routes, the three archived seed pairs, the identical six represented matrices, and the exact removed-witness input and target continuation. Only removed-view computation is repeated. For each article and fit, perform one native stock forward, one untouched forward, and six signed edit forwards. At the short and long width extrema require one archived-route versus explicit BF16 stock replay with exact physical write and vocabulary words. Require an exact replay of the stored removed-view supplied-answer NLL for stock, unchanged backbone and all edits. Replay the original FP64 forward-KL implementation and compare the archived scalar with absolute tolerance \(10^{-12}+10^{-10}\max(|x|,|y|)\), recording the exact match count and largest residual.

Use FP64 logits and probabilities for the two new terms. Represent the binary event with the gold logit and log-sum-exp over all other logits. Compute its complement mass from the log complement probability. Establish termwise nonnegativity to numerical tolerance and check per-token closure against forward KL directly on the original vocabulary. Report width and native precision checks with the enclosed owner-side scores. Aggregate equally over answer tokens first, then over both signs, paired seeds and articles. Report stock complement mass and the conditional other-token KL descriptively so the weighted term is interpretable.

## Prespecified additive decomposition of the contrast

For each route report protected minus angular sham for four quantities in nats per token. These are total forward KL, the gold-event term, the weighted other-token term, and other-token excess minus gold-event excess. The last quantity distinguishes which contribution is larger without dividing by a small total. Use a single eight-effect simultaneous interval family computed by the maximum absolute centered error in 20,000 whole-article bootstrap draws from PCG64(914071), retaining both width strata and their three paired seeds. Retain the signs and width-specific and seed-specific point estimates descriptively. Report all three directions in both routes.

Treat the extra KL as concentrated in the weighted other-token contribution when the simultaneous lower limits for the total difference, other-token difference and dominance contrast all exceed zero. Apply the corresponding rule with the gold-event and negative dominance contrasts if needed. An unresolved contrast remains unresolved. The result concerns the exact finite interventions on a repeated role. Any distribution-protected direction must use separate data for selecting the new direction and testing its effect.

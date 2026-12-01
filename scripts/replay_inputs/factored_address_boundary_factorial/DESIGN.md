# Proposed virtual-support boundary control for E136

E136's two weakest held codes were both 31.25% exact and had true candidate indices 0 and 4. They shared the high-zero code identity. That result motivates testing physical boundary location separately from digit identity and nearby symbol matches. The two end addresses had 65.63% clipped and 64.58% unclipped exactness. Clipping recovered one address and changed no all-16 result. The original direct comparator remains the performance reference.

## Change one normalization rule

Keep the 64 real sites $S=\{0,\ldots,63\}$, the same 15 linear address parameters, the E136 warm schedule, and all observed token and label inputs. With $u=1/8$, $a_i=\mathbf 1[X_i=y]$, $g_i=e^{-\tau(i-\mu)^2}$, and the existing floor $\epsilon=.02$, compare

\[
P_S=u+(1-\epsilon)\frac{\sum_{i\in S} g_i(a_i-u)}{\sum_{i\in S}g_i},
\qquad
P_\infty=u+(1-\epsilon)\frac{\sum_{i\in S}g_i(a_i-u)}{\sum_{i\in\mathbb Z}g_i}.
\]

The virtual arm assigns a uniform emission to every integer outside the recorded 64-slot context. The virtual support is the same for every row, code, and position. It uses no target-derived mask, synthetic labels at unobserved sites, or changes to the hard decision. The lattice normalizer depends on the fractional part of the center and is periodic under integer shifts.

Both arms retain the 64-site observed match products. The virtual normalizer and its analytic derivative can use the rapidly convergent Poisson form

\[
Z_\infty(\mu)=\sqrt{\pi/\tau}\left(1+2\sum_{k\ge1}e^{-\pi^2 k^2/\tau}\cos(2\pi k\mu)\right).
\]

At the largest scheduled $\tau=.5$, two harmonics suffice well below FP64 roundoff. If $q=e^{-\pi^2/\tau}$, the omitted relative series term is bounded by $2q^9/(1-q^7)$. Bound the derivative with the corresponding geometric sum weighted by $k$. An independent prospective fixture should compare both closed forms against a generously padded direct lattice sum, verify finite differences and positivity for near-edge and out-of-range centers, and compare exact row probabilities with a naive virtual-emissions enumeration. The permanent parameter count and update count remain the same. The virtual route adds two scalar harmonics per stream-code cell and no new dense match columns. Uniform spill can flatten the far-outside loss, so record center drift throughout.

## What population mass predicts

At a true integer address $t$, differentiating expected truncated mass gives $2\tau\operatorname{Cov}_{w_t}(i-t,r_i)$ up to the common positive floor factor. In the IID case $r_i=u+s\mathbf 1[i=t]$, with $s=7/8-\eta>0$. A truncated support at a left edge has a positive mean offset, so that covariance is strictly negative. It is positive at the right edge. For the symmetric decreasing Markov profile $r_i=u+s\rho^{|i-t|}$, unmatched tail sites also give outward drift. At a left-skewed support the positive-offset surplus has smaller match rates than the paired central sites. Weighting that surplus by offset decreases its match rate further.

On the full lattice $Z_\infty'(t)=0$. For IID distractors, only the true site has positive expected excess emission. Its mass has a strict maximum at $t$ because the Gaussian pairs outside and inside the real interval both enter the denominator. This applies to clean labels and the registered independent corruption. With correlated real distractors and uniform virtual emissions, the finite real excess remains asymmetric. At the left edge the remaining unpaired real neighbors give a positive derivative, and the right edge has the opposite sign. The proposed normalization can therefore exchange outward bias for inward drift under Markov dependence. A reflected, fully paired excess profile gives zero slope at the target.

These are population mean assigned-mass statements. The objective averages rowwise negative log probabilities. Noise, missing-emission variance, and differing per-row denominators can change its direction and size. The sign fixture should check the mean-mass result separately from a direct finite-difference check of the actual NLL. Neither is an optimizer-rescue guarantee.

## Independent matched test

Use a fresh, balanced 48-stream width-64 train roster, 16 examples per known code, 128 clean held examples per code, and exactly 1,024 E136 warm Adam updates. Cross native versus virtual normalization with IID versus 0.60-copy Markov training. Both generator cells retain the original 15% uniform-wrong label corruption. Pair initial parameters, base innovations, and corruption draws across the four arms. Fit the deterministic direct rectangle estimator separately to each regime from the same exposures. Four gradient fits double the principal match products relative to E136. No fits are needed for generating a second clean test emission regime. E136 used 10.50 process seconds for two fits. Budget approximately 22–30 CPU seconds for the prospective four fits before extra diagnostics, with one worker and a fixed resource cap.

Counterbalance physical position and code identity before generating contexts. Allocate 12 streams to each of four fixed additive code-to-address maps. Start with the identity map or rotate the high digit by four modulo eight. Apply each map with and without reflection $t\mapsto63-t$. The eight held definitions with $h\in\{0,3,4,7\}$ and $l\in\{h,(h+4)\bmod8\}$ then have four physical edge locations and four interior locations in every map. Each code identity moves between edge and interior under the map rotation. Edge means within four bins of either end. Reflection exchanges the left and right ends. Both the factored reader and direct rectangles still represent every mapping. The model receives code and context only. Address maps are used by the generator and grader.

Seal all fits and direct predictions before generating fresh held contexts. The primary boundary contrast is the paired virtual-minus-native change in **unclipped hard address exactness** on the eight crossing codes, separately at edge and interior. Within each training distribution, require an edge gain of at least 10 percentage points with paired 95% lower bound above zero, a positive edge-minus-interior treatment interaction with lower bound above zero, and an interior noninferiority lower bound of at least −3 points. Bootstrap streams within the four fixed map strata, keeping all arms and codes paired. Report the known-code floor and per-code simultaneous intervals, actual signed center error and pre-clip overrun, and the complete held roster with the original E136 floors. A comparison with the direct reference remains a separate decision.

Evaluate each sealed fit on both fresh clean IID and fresh clean Markov continuations. The hard predicted addresses are the same across evaluation emissions. Their differences come from training and support geometry. The answer metrics expose how correlation masks a wrong address, and errors at ±1 expose neighbor confusion. Record per-arm native NLL and PPL as conditional scores, plus a common truncated-width score for comparisons of learned addresses. A rescue in IID and little gain or inward errors under Markov is consistent with removal of truncation bias and a remaining dependent-distractor effect. A rescue that follows the high-zero code when it moves inside would leave the physical boundary explanation unresolved.

This design is pending review. No fixture, fit, or heldout generation has run for it.

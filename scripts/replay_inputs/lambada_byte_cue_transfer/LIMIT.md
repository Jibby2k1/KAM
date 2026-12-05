# Why a balanced pair can rule out short-context success

Give a decoder two equally weighted binary cases. The recent text visible to the decoder is exactly the same in both cases. Candidate A is correct in one case, and candidate B is correct in the other. The decoder must make the same prediction for both. A deterministic choice gets one case right. If the decoder assigns positive probability to both candidates and puts probability \(p\) to A, its mean binary negative log likelihood is

\[
-\tfrac12\bigl(\log p+\log(1-p)\bigr)\;\geq\;\log 2 .
\]

The bound is attained with a fifty-fifty distribution. The probabilities in this result are conditional on the two candidates. The limit assumes identical observed inputs and opposite verified labels. The LAMBADA cue-replacement diagnostic keeps observed suffixes equal and uses the original word as the only publisher-verified answer. Its edited alternative serves as a diagnostic contrast, so the balanced-pair theorem does not give that diagnostic a guaranteed accuracy or loss floor.

Lean 4.23.0 checks the exact hit count, the logarithmic bound and its attainment with warnings treated as errors. [Lean source](SameSuffixTwoWorlds.lean) · [Axiom audit](lean-verification.txt)

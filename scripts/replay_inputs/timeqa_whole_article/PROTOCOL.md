# Whole-article temporal cue binding on TimeQA

Use the existing whole-article audit and exclude every article previously
used in the same-paragraph study. Freeze 1,682 training, 358 calibration
and 381 test pairs from the original splits. Predeclare the 56 test pairs
where both annotated answers have nearby year evidence and at least one
candidate has another occurrence with a disjoint date neighborhood.
Report full and enriched panels. Supply the two values. For every
candidate mention in the article, crop a fixed window of 220 characters
on either side, preserving the annotated offsets. This is sparse
candidate-window reading of native whole articles, not open-domain QA.

## Scoring

Compare frozen date-conditioned MiniLM span logits, local-year scoring
and a fitted mention-wise semantic-plus-temporal score. The semantic
branch reads a fixed relation question without its date and masks
standalone years in the candidate window. It produces the same score
for both time queries. Subtract the no-answer logit in each local
context. A separate date branch reads proximity and overlap features
from years within 70 characters of the mention. Include article
position as an adjustable nuisance feature. Fit the four-weight
sum by the existing convex target-span objective with identical
regularization and bounds. Freeze per-arm rejection margins on
development, maximizing coverage at no more than 10% wrong reads per
attempt. Keep a frozen independent pooling arm with identical weights
and its own dev margin, plus a common-cutoff diagnostic using the
joint cutoff. A reference that injects the union of both endpoints'
annotated mentions removes other occurrences without labeling which
endpoint applies to the queried date.

At test, require the joint arm to exceed independent pooling by at
least five percentage points in both-correct recovery on the enriched
panel, with an article-bootstrap interval above zero and no increase
in wrong accepted reads. Report oracle address and native subgroups,
even if the primary gate fails.

## Targeted intervention

Select the first candidate with an annotated dated occurrence and an
unannotated occurrence in a disjoint, nonoverlapping date window.
Exchange their temporal feature vectors for both time queries at frozen
weights without changing semantic scores, positions or any score
marginals. Report native-answer retention. Where two other
non-annotated windows with disjoint year sets are eligible, exchange
their vectors as a matched structural sham, using the same candidate.
Report both denominators and do not treat the swapped tape as a source
of new verified claims. Score-level invariance is required for
independent pooling, even if its chosen within-candidate diagnostic
address changes. Use the same joint cutoff for each intervention.

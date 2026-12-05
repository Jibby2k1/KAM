# Native within-paragraph time swaps

Use the pinned TimeQA annotation release. Keep adjacent nonoverlapping
known intervals, two distinct single annotated values, and one original
paragraph with exact supplied answer spans for both. Choose the first
eligible shared paragraph. Keep all its other literal occurrences of
both candidates. Present the same paragraph and two candidates to both
queries, replacing only the date expression written from each annotated
interval. Use the first relation template from the release when it admits
a date placeholder, otherwise use a generic subject/relation question.
Exclude known earlier experiment titles by exact normalized comparison.
Fit on official train, use official dev for rejection calibration, and
score test only after sealing the fit. The selected pairs are English
Wikipedia excerpts and do not measure full open-answer TimeQA accuracy.

## Scores and checks

Compare frozen MiniLM candidate span scoring, a local explicit-year
reference, and a fitted mention-level sum of frozen QA and temporal
features. The fitter targets a uniform distribution over the annotated occurrences
with cross-entropy. Use nonnegative coefficients on year overlap,
year proximity and semantic score. Include a bias for whichever mention
occurs later in the paragraph as a shortcut control, allowing its
coefficient either sign. One fit is sufficient for the convex,
regularized objective. Compare the fitted joint score with a frozen
intervention that maximizes semantic and temporal evidence over occurrences
independently before pooling by candidate. The latter may combine cues
from different mentions. When there is only one mention per candidate,
the two procedures are algebraically identical. When there are multiple,
report both pair accuracy and the frequency with which maxima come from
different mentions. A calibrated reject threshold uses native dev
pairs, maximizing coverage at no more than 10% wrong certifications
per attempt. Break ties toward larger margins. All rows remain in the
denominator. Make advance/no-advance decisions on held pair accuracy with
article-cluster bootstrap and require at least five points over both
calibrated references with a 95% interval above zero against each. This is
a test of binding with supplied candidates and time descriptions.

Report separately the frequency of assigning the same candidate to both
time queries, answering both correctly, and retrieving an exact annotated
answer occurrence among all accepted candidate reads. Run frozen year
removal and a matched sham on the subset where both exist. Blank all
standalone years while protecting candidate mentions, or blank the same
number of four-letter words outside candidate mentions. Keep paragraph
length and question unchanged. Report the effect on original correct
value recovery and state how many native pairs qualify. Removing years
does not remove every temporal cue. As a geometry diagnostic report
pooled-score noncommutation, exact equality on singleton occurrences,
and the distribution of pair-level margin changes. This comparison does
not test broader pretraining benefits.

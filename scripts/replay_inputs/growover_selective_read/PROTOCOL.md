# A selective reader for dated fact revisions

Use GrowOVER-QA's supplied changed records rather than inferred links from
disappearing questions. After the exact-title VitaminC and WikiFactDiff
exclusions, train on 344 September–October pairs, calibrate on 195 November
pairs, and open the 221 December pairs only after freezing all fits and
cutoffs. Splits share no registered article ID, normalized title or exact
evidence witness. The overlap exclusion checks names, not all aliases.
Treat months as dataset snapshot bins. Supply both annotated candidate
values in deterministic order and use one evidence version per decision.
The candidate-constrained read measures neither full document search nor
open-ended QA. Keep the 13 natural competing-mention pairs as a separate
diagnostic and report the complete test set regardless of effect.

## Intervention and fitted arms

Evaluate the unmodified native witness. In a constructed stress condition,
add neutral index text that mentions both candidate values and neutral
filler with the same token count as the evidence. Randomize the witness
position and value order deterministically per case. The held month uses
a different index sentence from train and calibration. Remove the full
native witness for an unsupported control, leaving both candidate names
and neutral filler. As a matched sham, remove the equal-token filler
and keep the witness and index. The construction adds mentions only.
It does not simulate a second author independently asserting the fact.

The pinned frozen SQuAD2 MiniLM reads the question and passage, returning
the best token span logit sum for each literal candidate and the class-token
null score. Include raw span scoring with a dev-calibrated margin and the
unique-literal rule. Fit matched additive and SiLU candidate heads with
the same two learned projections and hidden width eight. Both heads
receive the same span margin, lexical overlap, count, token position and
frozen query–span cosine features, plus an explicit null option. Matching
uses shared train examples, seeds 13, 37, 79, the same regularizer,
softmax loss and optimizer cap. Train on native, stress and removal
panels. Fit cutoffs separately for each model and seed on stress and
removal panels. Choose the largest stress coverage subject to wrong
stress certifications and unsupported certifications each at most 5%
of their condition's attempts. Higher margins break ties. Include the
option to publish no certified values. No model selection uses test.

Compare both-correct coverage, incorrect equality, unsupported
certification, and per-article correct coverage. Pair bootstrap by
article and show all seeds. The first target is stress both-correct
coverage. Advance SiLU if it exceeds the additive head by five percentage
points, the paired interval excludes zero, all three seeds are positive,
and SiLU does not increase wrong equality or exceed 5% unsupported test
certification. Report the paired sham minus evidence-removal difference.
Compare natural competing mentions separately, without extrapolating
from their small number. A failure counts as evidence against this score
map under the specified features, not every nonlinear KAM design.

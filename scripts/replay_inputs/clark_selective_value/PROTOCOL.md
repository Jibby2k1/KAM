# Selective value extraction on archived CLARK-News text

This is a retrospective candidate-constrained experiment. It receives the
subject and relation, two annotated candidate values in canonical sorted
order, and a single unhighlighted article. It tests evidence sufficiency under
removal. It does not establish time-of-access or unrestricted extraction.
The article text is original source material as presented in CLARK-News.

## Split and freeze

Pin ERASE commit b93f898780b3cf40fedd4e9a00c51af9a27688bc.
Reuse the coverage audit's consecutive eligible changing records. Require
literal answer on the annotator's span and an exact text/date join. Exclude
ties on a state event date. Where multiple article copies qualify, pick the
minimum SHA-256 normalized-text digest per date and URL. Archive chronology
is not assumed. The test reserve is every non-sports-team relation. Calibration
is on sports-team pairs only, excluding any pair that shares an entity,
normalized article hash, article URL or publisher hostname with the test
reserve. Treat each subject as the resampling unit. Record the split counts.
If clean non-sports coverage is under 20 pairs or calibration has under 10
pairs, publish an eligibility stop.

## Arms and controlled removals

* Strong simple reference: certify an exact canonical candidate when it is the
  only one occurring in the whole article. Otherwise abstain. Fold case,
  whitespace and compatibility forms but require word boundaries.
* Proximity score: for each candidate occurrence, score a 24-token context on
  each side by coverage of tokens in the subject and the relation. Take the
  maximum score per candidate. A strictly higher-scoring present candidate can
  be certified when the score margin clears a threshold. Choose the threshold
  on calibration from observed clean margins, with accept-none available.
  Maximize clean coverage at no more than 5% wrong certifications per attempt
  across clean articles. Break ties toward a higher threshold. A singleton
  occurring candidate receives its own evidence score contrasted with zero.
* Gold value: inject the observed value as a ceiling, without treating it as
  an operational arm.

In the paired evidence removal, mask every exact normalized match of the
annotated support span. Construct a token-count-matched unrelated sham when
there is a contiguous span of that size within the article, excluding both
candidate names and every annotated support occurrence. Use the first eligible
window in document order. Report the eligible denominator, preserve all clean
panels, and compare the two removals on the same article subset. Separately
count removal articles in which the true string remains elsewhere. Residual
mention may or may not express the fact, so the main intervention reports
change in certifications and no full-abstention label is attached to those
articles. Masking a case where the true literal is gone is a sufficient
negative for this literal-witness mechanism.

A grouping comparison on each revision reports both-correct coverage,
wrong confident equality across actual changed values, and agreement for
two exact copies of an unchanged record. Count a pair as ungroupable whenever
either reading abstains. Report single-article accepted, correct and wrong
counts and the same results after both removals. A decision to advance the
proximity rule requires at least a five-percentage-point improvement on
both-correct coverage over the singleton rule, no additional wrong confident
equality comparisons, and greater correct-certification loss under support
removal than under matched sham. Failure leads to a better grounded reader
rather than relaxing the frozen thresholds.

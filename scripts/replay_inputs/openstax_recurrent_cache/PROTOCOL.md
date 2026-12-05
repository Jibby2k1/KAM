# Lexical memory and causal reliability on independently authored books

Train on OpenStax Introduction to Sociology and Psychology 2e. Reserve
four hashed chapter IDs per book for development. Hold out the complete
American Government 4e and U.S. History books as two named transfer domains.
Select ordinary prose paragraphs from the pinned publisher CNXML, in
collection chapter order. Remove duplicate normalized paragraphs and
verify no identical scored byte window crosses roles. The extraction
excludes exercises, lists, captions and metadata. Use article-level
training exposures and score native prose only. Hold weights fixed
across cache comparisons within a seed.

## Model and controls

On identical training targets, compare a byte decoder with local
suffix counts. For both bases, compare no cache and a long prefix
lexical cache. The stronger count base also gets a 128-byte cache
and a 4,096-byte cache, with separate development-only calibration.
Memory contains only observed continuation bytes at earlier positions.
Each lookup uses the 12 best positions ordered by suffix agreement
and recency, with no information from the future target or its label.
Rotate continuation bytes among far records (lag greater than 128)
while holding the actual text, cache keys, candidate count and score
weights fixed. Report equal-prefix perturbation checks. Test transfer
by book and resample chapters only within a fixed book.

For the 4,096-byte count-cache, compare a fixed gate, a stateless
gate and a recurrent score-history gate. The two adaptive gates
each have four fit coefficients and share exactly the same base and
cache distributions. Both use lexical strength and candidate count.
The fourth stateless coordinate is candidate agreement. The fourth
recurrent coordinate is a discounted trailing realized log-score gain
for a fixed quarter-cache mixture. Update it only after the current
target is observed. Reset at the declared 128-target window starts.
A frozen reset ablation erases this state, keeping all learned gate
weights, text and cache records fixed. Use one domain-independent
gate per seed fitted on the two development chapter groups jointly.

Require a fixed long-cache gain of at least 0.03 nats/byte over
counts in each held book, with positive chapter-paired intervals.
Evidence for a distinct long-context effect also requires positive
gain over the short cache and harm from the frozen far-value sham
in both books. Advance learned recurrence only if it improves over
both fixed and stateless gates by at least 0.005 nats/byte in both
books, with positive paired intervals, and frozen state erasure
hurts the recurrent arm. Publish separately the base decoder
comparison, all control metrics, and the native byte denominators.

Use three seeds 881431, 881449 and 881461, with 12,288
training windows of 128 targets per seed (1,572,864 bytes). The same
sampled windows are seen by that seed's decoder and counts. Select
64 nonoverlapping windows per qualifying development and test chapter,
or all available if fewer, by a hash of book and chapter ID. Optimize
on every byte of these windows. Train 384 batches of 32 windows at
the prior decoder size. Use counts up to five bytes with the
same development-selected smoothing grid as the TimeQA trial.

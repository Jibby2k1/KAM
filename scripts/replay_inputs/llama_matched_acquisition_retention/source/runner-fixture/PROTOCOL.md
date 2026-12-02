# E176. Native retention at matched acquisition and equal measured fit time

E160's original-coordinate native reference gained 0.02125 nats on held
PG-19 and increased old loss by 0.00063 for KAM. Dot gained 0.07242 and
increased old loss by 0.05139 at the same 64 updates. These observations
anchor an acquisition target of 0.015 nats relative to each architecture's
own frozen origin. They are historical, and cannot identify retention
at equal acquired performance.

## Fixed interventions and three clocks

Restore the exact age-256 weights and full per-parameter moments for the
six E160 trajectories. Keep the original parameterization and use original
fused AdamW, deterministic BF16/FP32 CUDA runtime, canonical gradient norm
clip 1.0, same four sites, 2,162,688 fitted parameters per architecture, and
the same E160 CE + 0.5 forward-KL teacher reward, rotating quarter-token
phase, B4 × 512 labels, 8-update rewarm to 8e-5 and cosine through age 64.
Use fresh PG-19 intervals and exactly the same minibatches and order for
the two architectures within each seed. Restore the two arm origins
independently, verify optimizer slots at age 256 and compare their frozen
weights and functions to their own exact archived parent pins. Save only
fixed-age adapter tensors and provenance at ages 0, 1, 2, 4, 6, 8, 10, 12,
14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60 and 64. Continuing a
single locked path through age 64 produces every saved stage.

Report the fixed age 64 endpoint and complete development curves. This
endpoint matches parameters, updates, supervised labels and shapes. It
can differ in elapsed device work. A separate equal-compute endpoint
matches measured cumulative synchronized fit time. Set the budget to
the minimum cumulative fit time at age 64 among all six paths, from timing
only. Use the last saved age within that budget for each path. Require all
selected times to use at least 90% of the locked budget. Report attained
times, ages and label counts. Separate fit time (forward, backward and
AdamW) from loading, synchronized diagnostics, weight pinning, asset
preparation and held scoring. Rotate matched execution order across fits.
Equal measured work refers to this GPU and stack.

For matched acquisition, compute every architecture/seed's new-development
wording-free token NLL gain relative to its own frozen age 0 on the same
32 books. Within each seed admit only paired ages with both gains within
0.004 of 0.015 and absolute pair mismatch at most 0.003. Select minimizing
(max target deviation, absolute pair gap, largest age, sum of ages,
KAM age, dot age), in that exact lexicographic order. No outcome or
old-domain metric selects a checkpoint. Require all three seed pairs for
the acquisition lane. Keep any failed seed visible and do not replace or
relax the target; age-64 and equal-fit-time endpoints remain evaluable
after fit and dev competence. The fit competence floor is age-64 new-dev
mean gain ≥0.005 in each architecture and ≥2 of 3 individually positive.
Seal those decisions, all weights/hashes, and the old-development slope
rules before any held evaluator accesses native held outcomes.

## Fresh sources and custody

Use DeepMind PG-19 publisher-train book identities as the E176 study's
disjoint fit, new-development and new-held roles. The last two are
held from these continuations; they are not claimed to be the publisher's
official validation or test partition. E160 used 96 of the 100 official
test books and cannot leave 96 fresh official test identities. Exclude
all author book IDs from verified prior manifests for six named PG-19
lanes, all E160 candidates as a conservative superset of E160 selections,
and any newly identified source-only portfolio reservation fixed before
candidate selection. Prefer 128 fresh fit books with two nonoverlapping
aligned 513-token windows per book, 32 new-dev books and 96 new-held books,
one window each. Reserve an exact fixed metadata-only replacement order
of 16 additional unused book IDs per role, only for objective invalid
or missing bytes or exact duplicate checks. Complete publisher train
catalog scan, 28,602 text objects, 150,000–400,000 byte bounds, exact
generation and checksum per object. No role can borrow from another's
reserve. No performance-dependent roster selection.

Reject duplicate author book IDs, raw hashes and NFKC/casefold/whitespace
normalized book hashes across all roles and known archives. Verify no
raw 513-token window overlap with any reserved earlier verified token
interval or the complete pinned Wiki/code/math anchor training, validation
and test tapes. Report the exact matched-subwindow comparator, tape coverage
and every unresolved prior source. Need pointer metadata from original
sources and exact archive manifest bytes. Historical base-model or
otherwise undocumented book exposure remains unknown. Same named
publisher collection is stronger evidence for domain fidelity than
source-population independence from pretraining.

Old-language retention uses pinned original WikiText-103-raw and
CodeSearchNet Python sources. E160's original old controls used slices
of temporary flattened test tapes. Independent E176 old-held uses
document-disjoint published validation article/project families outside
old-development and prior original retained article/repository sets.
Read neither held side until commit. Reserve target floors of 24 exact
Wiki articles and 32 Python repositories, one within-document 513-token
window each, balanced domain weights 1/2 and 1/2. Old development shares
the same predeclared Wiki/code probe across all arms (12 Wiki articles
and 12 Python repos) and may reuse original validation probes only when
exact document/project identities and bytes can be recovered. No guard
gradient is used. Exclude all E167 guard reservations conservatively.
Verify actual original anchor no-overlap by exact prepared corpora
document IDs or full hashing and streaming exact subwindow comparisons on
pinned tapes. Treat unresolved document/family overlap or low capacity
as a no-go for the native trial. Do not substitute alternative sources or
shorter windows based on any model result.

Keep all raw data and book/document identities out of the aggregate.
For readiness publish only source roles/counts, pointer payload and catalog
digest, independent family and exact token collision receipt, archive
manifest hashes and remaining exclusions to verify. Stage fit/development
and held assets in separate file trees. Commission only generated/disjoint
dev input before any native held inference.

## Matched-achievement retention interpretation

For each held selected point define G as the token NLL decrease on the
fresh PG-19 novel excerpts vs that arm's untouched fitted origin and R as
the mean old-domain NLL increase relative to that same origin, weighted
equally by Wiki and Python. Show G, R, absolute NLL, perplexity,
next-token accuracy, untouched Llama and frozen fitted rows separately
for each domain and seed. Use equal rows and token labels within each
comparison. Do not divide R by G or rank on the held G.

In the matched-acquisition lane, require both achieved mean held gains
at least 0.010 and `G_KAM-G_dot` two-one-sided equivalence at 5%. Its
crossed paired 90% interval must lie wholly inside [-0.005,+0.005] nats;
each fitted pair's absolute point gap must be ≤0.010. If it fails, report
the realized mismatch and descriptive retention contrasts. Never reselect
ages or claim retention at equal acquisition.

At the predeclared target gain .015, adjust small residual differences
using each architecture's fixed local old-dev slope versus new-dev gain.
For each seed pair use age-to-age slopes with both dev gains in [.005,.025]
and |delta gain| ≥.004, require calibration age support on both sides of
.015 and at least three qualifying pairs from at least two seeds per
architecture. Median the valid within-seed slopes per seed, then median
the eligible seed medians for that architecture. If unsupported, no
adjusted primary; individual raw contrasts remain descriptive. Freeze
beta before held access. Analyze `R*_arm = R_arm - beta_arm*(G_arm-.015)`,
display `R_KAM-R_dot` unadjusted, require agreement of direction for a
claim. Uncertainty is conditional on locked dev choices/beta; small
deviations supported inside observed dev range only. Report an adjusted
architecture difference ≥0.005 nats in magnitude with 95% paired interval
excluding zero and at least two of three favorable seeds, gated by
achieved held equivalence, before calling a practically meaningful
matched-gain retention difference. If adjustment changes sign or actual
gains fall outside the calibrated [.005,.025] support, no direction claim.

Use 8,192 resamples of paired seeds, with fresh PG-19 books, old Wiki
article families and Python repo families independently resampled within
each cohort, with shared seed draw and common group draws across both
architectures and all frozen ages. Historical E160 aggregation supplied a
planning target; its effects and gates are never pooled. Fit-time curves
answer a different compute-budget question and are useful even when the
gain equivalence gate misses.

## Bound and decision

Use three paired-seed fit allocations of at most 25 minutes and one
held scorer of at most 25 minutes. A generated/dev-only commissioning
check may use one 15-minute RTX allocation. Maximum total reservation is
115 GPU-minutes, never using Bala for this lane. Require actual projected
compute under physical bounds with 20% headroom and 120-second closeout in
every job. Record peak allocated/reserved memory under 80 GiB, synchronized
program subphases and any experiment stop. The historical E160 fit tasks
ran about 3:54 per seed and held 2:18 with many more trajectories. They
do not prove the projected dense development probes can run under the
new cap. No shifted branch, guard loss, update rotation, repeated old
held peeks or additional optimizer treatments.

Sources: [PG-19 publisher repository](https://github.com/google-deepmind/pg19),
[WikiText publisher documentation](https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset),
[CodeSearchNet publisher schema and repository splitting](https://github.com/github/CodeSearchNet#data).

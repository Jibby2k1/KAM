# Does typed payload equality protect a changed fact?

The earlier NEWS-COPY detector grouped 31 different reports in 167 test triples.
This study isolates the decision explicitly. It uses WikiFactDiff's package
annotations of old and new values for an unchanged subject–relation key. It
tests a structured read mechanism and a surface matcher under fixed inputs.
The experiment does not train or evaluate a language model.

## Source and split

Use the legacy Parquet file at revision
`bb17ffbff7b2d28e4cd12e251af3db50d7fa18ea`, SHA-256
`f570626179f1955b4e3fcbbd2bdf2eb3ecb9ef13c855d92fdeb02fbc9e0dec58`.
The legacy file preserves the old and new object annotations missing from the
maintained Parquet schema. Snapshot endpoints are 2021-01-04 and 2023-02-27.
Keep exactly one new and one obsolete object on a stable subject with the
temporal-functional flag, a single filled prompt marker, distinct typed values,
and distinct rendered value strings. Exclude duplicate subject–relation keys.
Use the full eligible census conditional on the frozen rules.

Test relations are Elo rating (P1087), head of government (P6), net profit
(P2295), winner (P1346), area (P2046) and number of episodes (P1113).
Dev relations are P3872, P35, P8477 and P1128. Other relations train.
Remove test subjects from dev and test or dev subjects from train. Record
relationship counts and a hashed manifest of keys per split. Relation selection
uses the source coverage audit alone. Selecting relations with multiple value
types was a design choice and limits inference beyond the held relations.

## Pair comparisons

For each eligible old record, compare text similarity with its actual new
value rendered in the same author-supplied template, with the exact old record,
with an old-value copy perturbed in case, punctuation and spacing, and with an
old-value copy rendered in one alternate author-supplied template if one exists.
The first pair must remain distinct. The other three must merge within a stable
origin. The text transformations are constructed. Score them before grouping
with SequenceMatcher, plus logistic and a width-8 SiLU classifier on the same
five similarity features. Match training examples and use three seeds for the
SiLU arm, reporting outputs as the mean score ensemble. Freeze the inclusive
cutoff for each arm on dev. Maximize mean acceptance of the three duplicate
types at at most 1% false merges on actual changed payloads, with an accept-none
option and ties resolved toward the higher threshold. Typed equality is a
structured reference that receives the value as data. Disallow merges across
distinct subject–relation keys in all arms. Count different stable origins that
have the same typed value separately. Those origins are different facts in this
dataset and do not establish editorial independence for one fact.

## Controlled read and decision

At the first endpoint the old record is visible and a constant competitor has
weight 1. At the second endpoint the old weight is 1, new weight is 3, and
competitor weight is 1. These weights are fixed design inputs, not estimated
attention. A copy of the old record arrives with weight 1. Group members each
receive their original weight divided by group size. Use chronological
visibility alone for the early endpoint. Compare no merge, stable origin only,
exact surface, learned surface, typed payload, and an oracle that selects the
latest typed record. Log loss is on the endpoint's true candidate. Report late
clean and three late copied panels as well as early clean, and isolate the
effect of visible stale copies. Use paired resampling of subjects within the
fixed test setting, without claiming uncertainty across relation inventories.

For a surface method to advance, it must meet the 1% false-merge limit and at
least 80% copy acceptance in each variant with nonzero test coverage. For the
typed mechanism, require zero actual-change false merges and exact invariance
in probability for the three copy interventions. The latter is a deterministic
check under supplied typed keys and equal copy weights. Neither gate implies
raw-text payload extraction, performance in pretraining, or discovery of exact
revision dates.

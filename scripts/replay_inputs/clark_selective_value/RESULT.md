# Reading a value from a news article before merging memory

On 31 CLARK-News revisions with two candidate values supplied, a local
context reader recovered both values for 18 pairs. A rule that certifies
only a unique literal mention recovered both for 12 pairs. The local
reader reported the same value for three genuine changes, versus zero
for the unique-mention rule. It failed the frozen merge criterion.

![Held revision coverage and controlled evidence removal](../../../docs/demo/media/clark-selective-value.png)

## Data and controls

[CLARK-News](https://aclanthology.org/2025.findings-naacl.168/) provides
source articles, selected evidence spans and annotated changing facts.
We used two consecutive dated records with distinct values, an exact
author-annotated span in each packaged article and a literal occurrence
of its annotated value. An initial source audit found 73 pairs. Excluding
ambiguous same-day state events leaves 71. We calibrated one threshold on
36 sports-team pairs and held out 31 other pairs spanning seven relations.
The 36 retain no test subjects, publisher hostnames, article URLs or
normalized article text hashes. Four sports-team pairs were excluded by
the split.

This is a retrospective study with two annotated candidate values supplied
in canonical order. Publication metadata and validity order support the
pair selection. The experiment did not verify independent snapshot capture
dates for both articles. The correct-candidate designation and evidence spans are withheld from both
operating readers. The stronger rule measures local subject and relation token
coverage around each candidate and can abstain on a tied or weak comparison.

| Held clean result | Unique literal mention | Local context |
| --- | ---: | ---: |
| Correct value certifications | 39/62 | 48/62 |
| Incorrect value certifications | 0/62 | 4/62 |
| Both versions read correctly | 12/31 | 18/31 |
| Confident false equality across changed versions | 0/31 | 3/31 |
| Correctly certified exact-copy cases | 39/62 | 48/62 |

Both values appear literally in 23 of the 62 clean articles. The
unique-mention rule abstains on those 23 articles by construction. Its
zero observed erroneous clean certifications apply to this
literal-supported sample. The two rules are simple extraction baselines,
and these scores do not establish open-ended extraction, learned KAM
transfer, or the safety of either rule at a population error threshold.

## Evidence intervention

For each held article, we removed the annotated evidence span or removed
the same number of tokens elsewhere where neither candidate occurred.
All 62 held articles admitted a sham. Correct local-context certifications
fell from 47/62 under the sham to 25/62 after evidence removal, a paired
difference of 35.48 percentage points with a 95% subject-bootstrap
interval of [22.58, 48.39]. The unique-mention difference is 20.97
points [9.68, 32.26], from 39/62 to 26/62. The span removal also produced
eight wrong certifications for each rule. The annotated answer remains
as a literal elsewhere in 40/62 articles after span removal, so the
absence of the annotated passage alone does not imply an unanswerable
article.

The result separates two requirements. A reader can measurably use a
piece of evidence and still release false equality decisions when the
two article reads share an error. The merge decision requires evidence
that each value was selected for the right subject and relation. A
unique occurrence of a name is a weak certificate once the supporting
statement is removed.

## Lean scope and replay

[Lean](SelectiveRead.lean) verifies that certifying the same value across
a true change implies that at least one certification is wrong. It also
proves that any sound deterministic reader must abstain when two cases
with different true values yield exactly the same observation. The
[compiler receipt](lean-verification.txt) records a warning-free Lean
4.23.0 check of both theorems and their axioms.

The [frozen protocol](PROTOCOL.md) and [receipt](results.json) include
the split rules, decision and counts. A second CPU run on Python 3.12
reproduced the full receipt byte for byte.

```sh
mkdir -p /tmp/kam-clark-input
curl -fL https://raw.githubusercontent.com/belindal/ERASE/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full/property_to_results.csv -o /tmp/kam-clark-input/property_to_results.csv
curl -fL https://raw.githubusercontent.com/belindal/ERASE/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full/external_sources.json -o /tmp/kam-clark-input/external_sources.json
python3.12 scripts/replay_inputs/clark_selective_value/replay.py /tmp/kam-clark-input /tmp/kam-clark-result.json
```

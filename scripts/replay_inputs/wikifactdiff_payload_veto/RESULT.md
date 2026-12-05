# Similar wording can hide a changed value

The width-8 SiLU text gate recovered 1,730/1,763 alternate-wording copies
(98.13%) and incorrectly merged 145/1,763 actual changes (8.22%). It failed
the frozen 1% false-merge limit after clearing it on dev (13/1,330, 0.98%).
The structured comparison joined all delivered copies and kept all old/new
pairs separate when given their typed values. This validates a memory
grouping rule conditional on accurate keys and values. Whether a model can
extract those inputs reliably remains open.

![Held pair acceptance and read losses](../../../docs/demo/media/wikifactdiff-payload-veto.png)

## Same inputs across methods

[WikiFactDiff](https://aclanthology.org/2024.lrec-main.1532/) compares two
Wikidata snapshots from 2021-01-04 and 2023-02-27. The experiment uses the
package's new and obsolete labels and its published sentence templates.
The claim changes come from the package. The wording variants, duplicate
multiplicities and candidate scores are controlled constructions. The
snapshot endpoints give two observed states. Individual change dates and
external verification of each claim were outside the comparison.

The subject- and relation-disjoint partitions contain 24,290 training,
1,330 development and 1,763 test cases. Each test case has four pairs.
Thresholds were frozen on dev. The two fitted arms consume the same five
similarity features. The logistic model has six parameters and each SiLU
fit has 57, so the result compares operational gates with different
capacity. All four optimizer fits converged.

| Gate | Changed pairs grouped ↓ | Exact copies ↑ | Format edits ↑ | Alternate wording ↑ | Frozen gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Edit | 0/1,763 | 1,763/1,763 | 0/1,763 | 0/1,763 | Fail copy coverage |
| Logistic | 46/1,763 | 0/1,763 | 1,763/1,763 | 501/1,763 | Fail both criteria |
| SiLU ensemble | 145/1,763 | 1,763/1,763 | 1,763/1,763 | 1,730/1,763 | Fail changed-value separation |
| Typed equality | 0/1,763 | 1,763/1,763 | 1,763/1,763 | 1,763/1,763 | Pass with supplied values |

Elo rating accounts for 1,419 test cases and contributes zero of the SiLU
gate's false merges. The errors come from changes in head of government
(100/140), winner (21/43) and area (24/55). Equal weighting across the six
held relation types gives 27.32% false merges for SiLU. The test also includes
578 same-relation typed values shared by different subjects, yielding 6,372
pairs of distinct subject–relation keys. These are distinct facts about
different subjects. The count gives a scope check for the grouping key.

## Why keeping the value matters

Let the probabilities be proportional to the fixed scores for the old
record (1), the new record (3) and a separate competitor (1). The clean new
value receives 3/5. An ungrouped stale copy adds one to the denominator and
cuts this to 1/2. Copying the old record in the typed arm gives two identical
scores a weight of 1/2 each. The old group still contributes 1, so the new
value stays at 3/5. Collapsing all three records under the stable origin would
also divide the new score by three. Its probability drops to 3/8.

| Read | Clean late loss | Exact stale copy | Format edit | Alternate wording |
| --- | ---: | ---: | ---: | ---: |
| No grouping | 0.51083 | 0.69315 | 0.69315 | 0.69315 |
| Stable origin only | 0.69315 | 0.98083 | 0.98083 | 0.98083 |
| Exact surface | 0.51083 | 0.51083 | 0.69315 | 0.69315 |
| SiLU surface | 0.52582 | 0.54948 | 0.54948 | 0.55535 |
| Typed equality | 0.51083 | 0.51083 | 0.51083 | 0.51083 |
| Latest typed record oracle | 0.28768 | 0.28768 | 0.28768 | 0.28768 |

Losses are nats per panel. The exact-surface and edit-threshold reads
coincide in this evaluation. All arms give the old value 1/2 at the first
endpoint, when only it and the competitor are visible. The alternate stale
wording increases the SiLU arm's loss by 0.02953 nats relative to its own clean
read, with a subject bootstrap interval of [0.02539, 0.03387].
The typed read is exactly invariant in all 5,289 stale-copy interventions.
The latest-record oracle uses the endpoint's known ordering and removes
stale alternatives, so it diagnoses a separate benefit from ordering.

## Formal scope

[Lean](TypedVeto.lean) checks that the joint key preserves changes in
either origin or value, that normalizing equal copies preserves the new
value's probability, and that a symmetric encoding of two distinct
values cannot recover the last value in both input orders. Real-valued
division uses standard axioms and the other three theorems use no axioms.
The [compiler receipt](lean-verification.txt) records the checks.

## Reproduce

The [frozen protocol](PROTOCOL.md) gives the selection rule, and the
[machine-readable receipt](results.json) includes every relation count,
partition hash, threshold, fit status and read. A repeat from the pinned
source produced the same JSON byte for byte. Dependencies used were Python
3.12, NumPy 2.5.5, SciPy 1.18.1, PyArrow 26.0.1 and Matplotlib 3.11.2.
The compact fit and replay ran on CPU.

```sh
curl -fL 'https://huggingface.co/datasets/Orange/wikifactdiff/resolve/bb17ffbff7b2d28e4cd12e251af3db50d7fa18ea/20210104-20230227_legacy/train.parquet' -o /tmp/wikifactdiff-legacy.parquet
python scripts/replay_inputs/wikifactdiff_payload_veto/replay.py /tmp/wikifactdiff-legacy.parquet /tmp/wikifactdiff-replay.json
python scripts/replay_inputs/wikifactdiff_payload_veto/plot.py /tmp/wikifactdiff-replay.json /tmp/wikifactdiff-payload-veto.png
```

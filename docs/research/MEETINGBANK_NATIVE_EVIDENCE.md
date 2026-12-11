# Does a frozen reader use genuinely old council discussion?

On MeetingBank council transcripts, a frozen Mistral-7B-Instruct-v0.3
reader predicts professionally written minutes better when the aligned older
discussion remains visible. The protocol was qualified in Seattle and kept
fixed on Boston and Long Beach. The held comparison
passes the prespecified pooled deletion gate.

![Paired deletion and restricted-access results on the independent Boston and Long Beach meetings](../demo/meetingbank-native-evidence.png)

## Matched interventions

| Contrast | Seattle qualification (24) | Boston and Long Beach held (32) |
| --- | ---: | ---: |
| Aligned deletion penalty over matched deletion | +0.984 [0.710, 1.274] | +1.056 [0.810, 1.299] |
| Aligned deletion penalty over intact | +1.133 [0.871, 1.400] | +0.849 [0.615, 1.078] |
| Matched deletion penalty over intact | +0.149 [0.034, 0.272] | −0.206 [−0.344, −0.074] |
| Aligned read gain over matched read | +0.384 [0.252, 0.531] | +0.448 [0.288, 0.626] |
| Aligned read gain over recent-only | +0.521 [0.403, 0.644] | +0.626 [0.448, 0.828] |
| BM25 512-token read gain over recent-only | +0.615 [0.375, 0.890] | +0.315 [0.178, 0.488] |
| Intact read gain over recent-only | +4.320 [4.100, 4.551] | +3.689 [3.451, 3.917] |

All values are nats per teacher-forced reference token and paired 95%
intervals over meetings. Boston's deletion contrast is
**+1.332 [0.896, 1.778]**.
Long Beach's is
**+0.779 [0.568, 0.974]**.
The held panel contains **2,504** reference targets.
The automatic 512-token BM25 selector covers an average
**14.3%** of the aligned transcript span and has zero overlap on 11
of 32 meetings. With 512 arbitrary token positions, even an oracle could
cover at most **81.0%** on average because many segments exceed the budget.
The observed score is well below that ceiling, which suggests retrieval
has room to improve at the same budget. The cap is token-wise and does
not require contiguous blocks. The aligned span is a proxy for evidence,
with no sentence-level sufficiency guarantee.

The source provides transcript excerpts, recording intervals, and the
minutes aligned to agenda items. We join nonoverlapping excerpts from each
meeting in chronological order, with their original transcript text and
recording-time cues. The prompt asks for a fixed agenda item by ID and
type. In each pair, the aligned and matched removals zero exactly the same
number of embeddings. The matched text comes from a different aligned
interval in the same meeting. The query, reference prefix, and all
positions stay fixed. The restricted-access comparisons keep the
last 512 transcript tokens and expose the recorded aligned interval,
the matched interval, or a fixed 512-token lexical read.

The official item-level splits share source meetings. We used
one item per meeting and split by municipality. Seattle alone determines
the qualification decision, which requires positive lower bounds for
aligned deletion versus both matched deletion and intact. Boston and Long
Beach did not enter the decision. The benchmark controls causal use by
an existing reader. The scored outcome is reference likelihood on the
constructed agenda-query task. Generated-summary quality and trained
writer transfer remain open.

[MeetingBank dataset and data layout](https://meetingbank.github.io/dataset/) ·
[MeetingBank paper](https://aclanthology.org/2023.acl-long.906/) ·
[Pinned metadata release](https://zenodo.org/records/7983743) ·
[Seattle aggregate](meetingbank-evidence-qualification.json) ·
[Held-cities aggregate](meetingbank-evidence-held.json)

HiPerGator jobs 55202638 and 55202909 sealed the tapes.
55202699 ran qualification. 55203039 scored the held reader.
Raw transcript data, token tapes, reference strings and activations were
kept private. The archive includes its own license notice.

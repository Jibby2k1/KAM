# Historical token identities improve ordinary prediction

The same older keys yield different predictions depending on what the
receiver reads from them. The frozen contextual attention path gains
little on ordinary prose. A separate value path that votes for the
selected historical token IDs produces a clear gain on development.
It preserves the local distribution as a fallback.

## Separate token identity from contextual value

The selector finds historical continuations of the current visible
suffix and supplies two older keys per attention head. The fixed
contextual reader consumes the hidden values at those keys. The
explicit token receiver pools their token IDs into a categorical
distribution, summing votes when multiple keys carry the same token.
The native-weight version retains the selected keys' relative
attention scores within each head. The uniform version gives the two
selected keys equal weight. Both average across heads. These readouts
change how the same selected records are used.

Let $p$ be the local prediction and $c$ the categorical vote. The
receiver predicts $(1-a)p+ac$, using a learned scalar $a$. The three
matched six-parameter gates use the same inference-visible features
and the same next-token loss. Each gate mixes its assigned candidate
distribution with the local prediction. The gates share the same fit hosts and 64
updates. Their contextual comparison uses the entire frozen
suffix-reader prediction as the older endpoint.

For example, when the local prediction gives a token 10% probability,
the selected token distribution gives it 50%, and the gate is 0.2, its
prediction rises to **18%**. Tokens outside the selected set are scaled
by **0.8**. Lean verifies that uniform outside-support scaling,
the normalized inner mixture on selected tokens, and the mass
preserved when duplicate token votes meet.
[Lean proof](TokenValueMixture.lean) · [Compiler and axiom audit](TokenValueMixture.audit.txt)

## Development gate

The three fixed warm checkpoints use 128 fitting hosts and a separate
128 previously evaluated development hosts. Each role has 32,768
target bytes per checkpoint. The native-weight explicit receiver
clears all four preregistered development contrasts:

| Compared with | Native-weight token receiver gain (bits/byte) | Joint paired 95% |
| --- | ---: | ---: |
| Local read | +0.0974 | [0.0752, 0.1212] |
| Matched learned contextual mixture | +0.0975 | [0.0753, 0.1213] |
| Fit-selected constant token weight | +0.0422 | [0.0357, 0.0493] |
| Its own different-host token sham | +0.1532 | [0.1252, 0.1829] |

Each fitted receiver also has a fit-selected constant-weight control.
The sham freezes the true gate features while substituting another
host's distribution. The uniform token receiver gains **0.1215
[0.0963, 0.1480] bits per byte** over local on development.
Both token receivers retain the same suffix candidates and backbone.
The newly learned path changes the output receiver.

## Transfer to unopened December sources

Fit replay uses only the original data and verifies the fitted
trajectories and constants before persisting the gate hashes.
The chronological test uses two fixed 256-byte target windows per
document on 18 federal texts and 20 NASA releases. The source audit
excludes exact normalized 64-byte overlaps with archived fit,
development and earlier held windows and between new windows. NASA
is a distinct technical publisher. The federal role is new in
documents and dates, with a publisher represented in earlier work.
No result from either new role chose a parameter, weight, checkpoint,
or threshold.

![Local, contextual, fixed-weight and wrong-document contrasts for both token value receivers on all three roles](../demo/explicit-token-value.png)

| Gain over local (bits per byte) | Native-weight token values | Uniform token values |
| --- | ---: | ---: |
| Federal, 18 documents | +0.206 [0.098, 0.384] | +0.250 [0.124, 0.452] |
| NASA, 20 documents | +0.080 [0.056, 0.107] | +0.115 [0.085, 0.146] |

Both receivers clear the joint held gate, with positive paired
lower bounds against local, the contextual mixture, the
fit-selected constant, and their own different-document shams on
each role. For the primary native-weight receiver, gains over the
contextual mixture are **0.207 [0.098, 0.385]** on federal and
**0.080 [0.056, 0.107]** on NASA. Gains over its fitted
constant are **0.081 [0.040, 0.154]** and **0.038 [0.031, 0.045]**.
Uniform votes give larger gains than native-weight votes on
both roles. Intervals resample documents and paired seeds.

The primary receiver improves over local on **17 of 18 federal
documents** and **19 of 20 NASA releases**, averaging the matched
seeds within documents. Dropping any one document leaves the
pooled gain at least **0.127 bits per byte** on federal and
**0.072** on NASA. These leave-one-out checks are descriptive.

The learned value-path improvement transfers within this frozen
backbone setup. The two-new-role evidence is limited to **9,216**
federal and **10,240** NASA target bytes per seed. It establishes
ordinary next-token gain and causal dependence on correctly placed
historical token identities in these panels. It does not establish
an end-to-end pretraining or generated-answer gain, and the
matched contextual control leaves open comparisons to stronger
variable-order lexical and count receivers.

## Relation to pointer and cache models

Pointer-sentinel models mix a vocabulary distribution with a copy
distribution over earlier tokens. Continuous neural caches weight
historical token values by similarity of stored activations. The
tested receiver uses a related probability mixture. Its contribution
here is the controlled intervention at an identical causal successor
key set, which isolates explicit token identity from contextual value.
[Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843) ·
[Improving Neural Language Models with a Continuous Cache](https://arxiv.org/abs/1612.04426)

HiPerGator jobs 55209085 and 55209321 fit on development roles
and replay the fitted gates on both chronological roles. The
source audit is 55208864. Raw texts, per-token rows and gate
weights remain private.
[Development aggregate](explicit-token-value-development.json) ·
[Chronological aggregate](explicit-token-value-chronological.json) ·
[Earlier frozen attention interventions](CAUSAL_SUFFIX_VALUES.md)

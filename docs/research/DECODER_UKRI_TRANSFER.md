# Predictive decoder directions transfer to UKRI research news

The fitted rank-16 spectral edit improved next-token predictions on
64 articles from UK Research and Innovation (UKRI). At the primary
8,192-update checkpoint it lowered loss by **0.01134 bits per byte**
over the unedited model and by **0.00585 bits per byte** over the
strongest edit control, a gradient selector in rotated bases.
The prespecified 2,048-update replication also cleared every
comparison.

| Control | Gain at 2,048 updates (bits per byte) | Gain at 8,192 updates (bits per byte) |
| --- | ---: | ---: |
| Unedited | +0.01071 [0.00778, 0.01557] | +0.01134 [0.00798, 0.01402] |
| Full donor direction | +0.00511 [0.00361, 0.00645] | +0.00816 [0.00501, 0.01155] |
| Rotated gradient selector | +0.00437 [0.00311, 0.00599] | +0.00585 [0.00423, 0.00765] |
| Donor-energy PCA | +0.00507 [0.00365, 0.00622] | +0.00856 [0.00560, 0.01199] |
| Unselected random subspace | +0.00875 [0.00642, 0.01263] | +0.01010 [0.00685, 0.01243] |

The intervals form one simultaneous 95% family across both checkpoints
and all five controls. Effects are paired over three training seeds and
64 article clusters. Both checkpoints clear the preregistered margin
of 0.001 bits per byte over unedited and zero over every edit control.

![The frozen predictive subspace clears every matched comparison on UKRI articles](../demo/decoder-ukri.png)

## Publisher and split integrity

The 256 windows come from 64 dated UKRI news articles, four
256-target-byte windows per article. The selected articles run from
February 3 to December 3, 2026. The initial July–December acquisition
yielded 48 qualifying articles after filtering, so we widened the
calendar eligibility to January–December before any scoring and kept
the 64-article quota. The UKRI domain and subdomains are absent from
both fit host manifests. The articles postdate the pinned December
2024 FineWeb-Edu revision used for the web training data.
[UKRI news archive](https://www.ukri.org/news/) · [Pinned FineWeb-Edu revision](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/commit/fc9850dff5e2d0f8f776efe41b24a1c49556cfc5)

We checked 179,214 normalized 64-byte spans in the selected windows
against 20 archived tapes comprising 117,578 windows, including
both actual fit tapes, development, and previously opened publisher
tapes for this model series. The selected windows had zero exact
matches. Candidate windows with matches were excluded before sealing.
This test checks exact spans after whitespace normalization.
[Source URLs, dates, hashes, and overlap receipt](decoder-ukri-source-receipt.json)

## What transferred

The same fit hosts supplied the learned subspaces and the matched
controls. Calibration scores reproduced the fit-audit run before
the held tape was evaluated. The projection filters the broader-data
donor block's change on the replay model's input. Each edit is clipped
to the same per-window norm and applied to the frozen recipient.
The learned directions therefore transfer to an unseen publisher
when the donor change is available. A trained adapter would have to
produce its own change from causal recipient states.

Moving the 2,048-update projection to the 8,192-update model yields
a descriptive gain of 0.00129 bits per byte over unedited, compared
with 0.01134 for the stage-local fit. The first-order prediction for
the local final-stage edit was 0.02005 bits per byte. HPG job
55085269 completed all three seeds on one university GPU. Independent
article-first aggregation verified all ten paired contrasts.
[Aggregate results](decoder-ukri-aggregate.json) · [Fit-audit study and Lean proofs](DECODER_SPECTRAL_SUBSPACE.md)

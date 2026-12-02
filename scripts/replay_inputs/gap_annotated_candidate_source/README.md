# E188 · GAP source qualification and replay

**E188 admitted 96 development snippets from author validation and 384 held snippets from author test.** The publisher releases contain 454 and 2,000 snippets, respectively. The author development file remained outside the acquisition. All three native spans reconstructed their annotated text for every publisher row. The selection meets the registered one-case-per-normalized-title rule and equal four-cell quotas. [Source result](SOURCE_RESULT.md) · [Frozen protocol](GAP_PROTOCOL.md)

| Source census | Development | Held |
| --- | ---: | ---: |
| Original snippets | 454 | 2,000 |
| Distinct normalized article titles | 328 | 1,825 |
| Eligible rows before one-per-title selection | 295 | 1,379 |
| Eligible unique normalized titles | 238 | 1,297 |
| Admitted | 96 | 384 |

The two prior title catalogs yielded 38,803 distinct normalized keys after union. They excluded 22 development and 50 held rows across 15 and 42 normalized titles. The native split files had zero cross-split normalized title matches and zero conflicting labels on exact snippets and offsets. The audit covers these committed title catalogs and the recorded normalization rules. Unknown redirects, historical MediaWiki page IDs, and other prior-source exposure are outside that coverage. [Aggregate source and overlap receipt](receipts/source-qualification.json)

Human GAP labels mark pronoun–name identity. The fixed non-mention windows provide lexical geometry for a future comparison. They carry no human cue annotation or semantic intervention label. No reader prompts, model inference, or GPU work were part of E188. An annotated-candidate reader is a separate task from official GAP mention detection. [Publisher GAP documentation](https://github.com/google-research-datasets/gap-coreference/tree/83135f26025cdd705c04f77e940d0c9201116b80) · [Original paper](https://aclanthology.org/Q18-1042/)

## Verify and replay

Run the standard-library public verifier from the package directory.

```sh
python3 -B verify_public.py
```

Authorized offline replay requires the original captured GAP archive root and the two exact local reservation catalogs named in `gap-design.json`. It checks every locked publisher file and prior catalog, reproduces the same count receipt, regenerates the separate private maps in a temporary directory, and checks their digests and independent joins. No network access is needed. All private source, article and case values remain outside the package.

```sh
python3 -B replay.py \
  --archive-root "$AUTHORIZED_E188_CAPTURE" \
  --reservation-root "$AUTHORIZED_PRIOR_CATALOGS"
```

The archive root must contain `publisher-meta-private` and `author-source-private` from the original capture. The reservation root must contain the `vitaminc_canonical_capacity_v3` and `tabfact_small_source` catalog directories. Replay discards private temporary outputs after verification. The package includes original author Git blob pins and attribution references. Reuse of the underlying Wikipedia snippets follows their applicable source attribution terms. [Wikimedia attribution terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

# Wikimedia literal membership development check

The age-prefiltered panel passed dated metadata availability. A bounded development check then asked whether the exact aged panel provides authored literal-link changes inside matching, explicitly named source sections. The scope was development source feasibility.

The metadata replay reproduced the full category response commitment, the 12 selected page-group commitment, and all earlier endpoint-count summaries. Earlier exact per-row endpoint identities had been discarded. This replay created and froze a fresh commitment to the ordered exact endpoints before requesting content. The main-slot metadata and independent UTF-8 byte length and SHA1 matched for all 20 unique revisions, totaling 20,550 publisher-declared bytes. [Pre-body seal](prebody-seal.json) · [Content protocol](body-protocol.json)

| Cohort | Verified pairs | Pairs with a qualified named section | Qualified unchanged sections | Qualified changed sections | Exact one↔two |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early | 6 | 0 | 0 | 0 | 0 |
| Late | 6 | 1 | 2 | 0 | 0 |

Six pairs lacked any shared named section, five had unresolved document boundaries, and the remaining pair had one unresolved shared section in addition to its two clean sections. The two clean sections retained seven literal memberships. Both registered change gates required at least two qualifying page groups per cohort and failed. The coverage floor limits the conclusion to this exact parser and source scope. The unqualified pairs remain unknown. A listing establishes only membership of an authored link in the inspected source region. It cannot establish historical category assignment, alias validity, or entity absence. [Count-only result](../../../results/general_benchmarks_evidence_loss/ld-wikimedia-literal-membership-development.json)

## Offline verification

Run from the repository root.

```sh
python3 scripts/replay_inputs/wikimedia_literal_membership_development/acquire_and_compare.py
python3 scripts/replay_inputs/wikimedia_literal_membership_development/verify_receipts.py \
  results/general_benchmarks_evidence_loss/ld-wikimedia-literal-membership-development.json \
  results/general_benchmarks_evidence_loss/ld-wikimedia-disambiguation-age-prefilter.json \
  scripts/replay_inputs/wikimedia_disambiguation_age_prefilter/prefilter-lock.json
```

The generated fixture checks hash, size, scope, duplicate and malformed boundaries, stable section keys, exact one↔two, replacements and counterpart-anchored absence. It uses invented data and makes no network request. The experiment independently parsed the accepted narrow grammar with a line-regex reader and a state/cursor reader, sharing a fail-closed lexical safety guard. The code reports their agreement for normalized keys and exact target character spans. Human adjudication remains a separate step.

This package includes exact executable sources and provenance/count receipts. No article text, excerpts, page/revision identities, target keys, section names, editor fields or model outcomes are released. The original run verified retrieved bytes in memory. Reopening published revisions requires the private sealed identity manifest and matching current upstream responses, within separately authorized scope. [Revision API](https://www.mediawiki.org/wiki/API:Revisions) · [Link syntax](https://www.mediawiki.org/wiki/Help:Links) · [Wikimedia attribution terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

# Wikimedia age-prefiltered revision metadata

This pass applies the preregistered T–U category slice and pre-2020 age screen to a fresh source panel. It deduplicates the new category rows against all 25 members of the earlier slice by stable page ID and normalized title. The first 12 eligible groups are assigned alternately to the two registered date pairs and locked before endpoint metadata requests. Each cohort needs at least five complete pairs and two changed visible SHA1s. [Prospective protocol](../wikimedia_disambiguation_metadata/prospective-source.md) · [Exact executable protocol](protocol.json)

The interpretation is dated revision-metadata availability for current category members. HTTP status, metadata availability, and visible SHA1 changes do not determine direct literal-link membership, historical category status, or alias validity. The preceding unscreened slice and its completeness shortfall are independent. [Earlier count-only receipt](../../../results/general_benchmarks_evidence_loss/ld-wikimedia-disambiguation-metadata.json)

The age screen accepted 12 groups in 17 checks, after finding five without a visible pre-2020 revision. All 24 returned groups were disjoint from the previous roster. Both six-page endpoint cohorts met their thresholds, with 6/6 complete pairs each and 3/6 versus 5/6 differing visible SHA1s, respectively. The pass used 42 of at most 49 metadata calls. [Count-only result](../../../results/general_benchmarks_evidence_loss/ld-wikimedia-disambiguation-age-prefilter.json)

## Verification

From the repository root, run the generated fixtures and then verify the recorded source hashes, grouping counts, selection lock, cap and decision.

```sh
python3 scripts/replay_inputs/wikimedia_disambiguation_age_prefilter/age_prefilter.py
python3 scripts/replay_inputs/wikimedia_disambiguation_age_prefilter/verify_receipt.py \
  results/general_benchmarks_evidence_loss/ld-wikimedia-disambiguation-age-prefilter.json \
  scripts/replay_inputs/wikimedia_disambiguation_age_prefilter/started.json \
  --lock scripts/replay_inputs/wikimedia_disambiguation_age_prefilter/prefilter-lock.json
```

The fixture simulates a stable identifier/title bridge, normalization and duplicate handling, failed age quota, warning, HTTP refusal, freeze ordering, and insufficient changes. It uses generated identifiers and never makes a request. Receipt verification independently recomputes the thresholds from counts. This release contains the exact live runner, protocol, fixture, start receipt, selection lock and count aggregate. Whole-artifact commitments preserve provenance without publishing source rows. Public replay verifies the decision and code; revalidating the exact upstream rows against those commitments requires the original responses.

The original execution used Python 3.9.6 with Unicode data 13.0.0 for title normalization. A newly authorized live study requires the exact original private 25-member metadata file as the exclusion roster and a fresh, empty output directory. Live category membership can change. Each request is serial, uses the official API and an identifying user agent, and respects backpressure. [Official category API](https://www.mediawiki.org/wiki/API:Categorymembers) · [Official revision API](https://www.mediawiki.org/wiki/API:Revisions) · [API etiquette](https://www.mediawiki.org/wiki/API:Etiquette)

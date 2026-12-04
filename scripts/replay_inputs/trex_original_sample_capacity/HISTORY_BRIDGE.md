# Exact historical identity bridge for the T-REx source census

The old hashes already commit to the legacy encoding. Do not rehash them into a T-REx namespace. Instead, compute the old typed hashes from each already-authorized T-REx document and match against the historical in-memory sets. Ordinary T-REx source aliases and connected-component logic remain in the census.

| Historical input | Exact fields compared | Remaining boundary |
| --- | --- | --- |
| All 13 original Natural Questions manifests | Old title SHA-256, reproduced with the pinned title normalizer | Title commitment does not establish original rendered body, question equivalence, or all project NQ roles. |
| Optional old NQ owner projection | Named reconstructed article titles, full visible bodies, and explicitly retained whole witness sentences | The original program admits only publisher bodies whose known ID and old title/question commitments reconcile. The bridge rechecks all old ID commitments when both inputs are supplied. Missing bodies and revisions remain unknown. |
| Optional old HotpotQA live-token projection | Retained 192-case titles and context bodies, as well as author support sentence hashes when the exact two publisher files were supplied to the old producer | No bodies from the missing native ordered top-64 role. Historical retained context does not imply full page or exact prompt reproduction. |
| Optional old HotpotQA reader evidence-fit projection | Independently pinned legacy evidence titles | No source bodies from this title-only input. |
| Optional old 2Wiki fit64 projection | Retained passage titles and bodies | No separately authored witness hashes or recovered native 167-case projection. |
| QuAC, MAVEN, WikiSQL, Wikidata | Unavailable in this bridge | The existing MAVEN history bank projects records from other corpora. It does not establish which MAVEN article or sentence was used. An independently bound owner role would be a separate addition. |

Candidate titles reproduce the old NFKC, casefold, underscore and whitespace sequence. Candidate bodies and evidence reproduce the old normalized exact-text hashing. Compare the complete supplied T-REx article to a historical body, and only supplied explicit evidence spans to historical witnesses. No substring, paraphrase, paragraph inference, redirect or title-to-QID conversion is introduced. Old query, ID and input-token commitments remain attachment evidence for NQ bodies and do not become cross-dataset search keys. Every role × namespace stays partial or unavailable at the project level even if one historical artifact is fully projected.

The factory authenticates the three legacy code files by exact SHA-256. The 13 original manifests go through their original registry and 488/392/880 identity reconciliation. A supplied cross-domain capsule must be an owner-only regular file in an owner-only directory and independently SHA-pinned. Its named authorities are checked against the registered historical artifacts. The module writes no private files and prints only an aggregate when used directly. Use Python 3.11 or newer, as required by the pinned old projector.

```python
from historical_alias_bridge import load_bridge

bridge = load_bridge(
    legacy_code_dir=legacy_source_dir,
    nq_manifest_dir=public_original_nq_manifest_dir,
    ledger_path=existing_owner_cross_domain_capsule,
    ledger_sha256=independently_recorded_capsule_digest,
)
direct_hits[ordinal].update(bridge.match(title, text, explicit_evidence_sentences))
legacy_safe = bridge.coverage()
```

Call `match` for every admitted publisher document before eligibility and carry each hit through the ordinary graph's final root, including ineligible records that bridge to eligible candidates. Keep `legacy_safe` separate from the T-REx-native history projection receipts so differing hash spaces never merge without a verified comparison. The bridge returns roles and namespaces only. Never serialize its internal digest indexes. Omit both ledger arguments when the prior owner capsule is unavailable. The earlier exact [projector documentation](../nq_publisher_train_source/HISTORY_PROJECTIONS.md) specifies the owner-only paths and flags for recovering that already authorized artifact.

Run the generated fixture with `python3.11 -B fixture_historical_alias_bridge.py --legacy-code-dir <pinned-original-projector-directory>`. It synthesizes all 13 manifest shapes and the 880-ID denominator, proves the legacy-vs-native normalization distinction on invented Unicode, confirms role/namespace routing and source authority binding, and rejects tampered artifacts. No production role, T-REx member, or scores entered validation.

# E325 QuaRTz source-only stage

The frozen prospect and its public metadata pins are included byte for byte. This stage runs the ordinary label-blind source qualification, followed by an optional exact-clean parent census. It never implements publisher gold scoring, any model run, or the separately authored intervention panel.

## Exact contact envelope

The only resolver URLs are the immutable `train` and `validation` Parquet paths in SOURCE_PINS_QUARTZ.json. The revision is `28c1dbb56caf81799296cb17892fa73402e23464`. There are no other source objects or redirect fallbacks in the runtime. Serial requests are spaced two seconds or more within a phase, use a 12-second connection timeout and send identity encoding. New code or path shapes require their own review. Command execution and network permission are separate from this package. [Ai2 file listing](https://huggingface.co/datasets/allenai/quartz/tree/main/data) · [Publisher revision history](https://huggingface.co/datasets/allenai/quartz/commits/main).

| Phase | Authorized shape | Bytes read |
| --- | --- | --- |
| `head` | One HEAD to the train resolver and one HEAD to the validation resolver. A direct 200 or one 302 header response is eligible. Require the exact repository revision and a strong publisher content SHA-256 and encoded length for each object. The program never follows a HEAD redirect. | Zero body bytes. |
| `acquire` | After separately reviewed admission, one conditional GET per exact previously sealed route. For a direct publisher object, send the approved strong ETag in `If-Match`. For an approved signed storage object, send `If-Match: *` on the exact owner-private URL sealed by HEAD, and verify the resolver's prior LFS SHA-256 against the returned bytes. `If-Match: *` checks existence, and the local length/hash verification binds the representation. | At most 500,000 train and 100,000 validation bytes, at most 600,000 in total. The declared length must equal the admitted HEAD length. Only HTTP 200 is read. |
| `materialize`, `audit` | Owner-local only. No HTTP client is constructed by either command. | Files bounded and authenticated before interpretation. |

The only eligible signed redirect is an exact HTTPS `cas-bridge.xethub.hf.co` locator with the pinned Xet scope, bounded SigV4 shape and recognized query keys. Userinfo, ports, unrelated host/path, unrecognized or duplicate query keys, query substitutions, ranges, encoded HTTP payloads and additional redirects fail closed. The actual signed URL is kept in mode-0600 owner custody. Safe receipts include method, status, role, lengths, content and locator digests and approved host, with no URL signature or credentials. The GET phase reauthenticates both HEAD receipt and locator custody with separate provided pins. A locator that expires or an unrecognized provider representation stops the attempt. There is no refresh, retry, fallback or unplanned eligibility from this stage. The external authorization can bind the manifest digest, reviewed HEAD receipt SHA-256 and code/hash/byte ceilings without transferring the locators.

## Owner-local projections

The exact registered Parquet footer field inventory is `id`, `question`, `choices`, `answerKey`, `para`, `para_id`, `para_anno`, and `question_anno`. The file is pinned before opening a bounded in-memory decoder buffer. Parsing the footer for shape and row count does not read answer or annotation column values. The local dry checks use a strict Arrow-shaped fixture because PyArrow is unavailable in this local Python runtime. A future native run must qualify the intended decoder with generated Parquet first. [Ai2 schema and counts](https://huggingface.co/datasets/allenai/quartz/blob/main/README.md).

| Role | Exact allowed fields | Exclusions |
| --- | --- | --- |
| Train ancestry | Private zero-based ordinal, author `id`, `para_id`, verbatim `para` and `question` | No training choice, gold, annotation or confidence column values requested. |
| Validation ancestry | Same closed five-field private schema | No options or presentation tags serialized. |
| Validation reader | Private zero-based ordinal, verbatim `evidence`, `question` and two ordered choice texts | No author ID, parent ID, native answer, annotations, source or flip state. The original A/B presentation tags are read solely to validate order and then removed. |
| Public envelopes | Fixed phase and scope codes, aggregate counts, artifact-level SHA-256 and booleans | No evidence, questions, options, ID/parent strings, per-example digests, answers, source rows or locator secrets. |

Exactly 2,696 original train rows and 384 original validation rows are required. Reject changed role or field inventory, extra filenames, cross-role duplicate IDs, unlabeled or reordered A/B presentation, empty or normalized duplicate option strings, loose additional option fields, malformed strings, reordered ordinals or ancestry/reader mismatch. Reject modified receipts, mixed roles and filename substitutions even when replacement file hashes are supplied. A future scorer needs its own approval and separate custody. This program has no native gold decoder.

## Prior-source containment and gates

The prior input is an optional independently reviewed owner-local key directory. Review its manifest hash before handing it to the auditor. The manifest schema requires each exact named prior scope, its origin and extraction-review hashes, partition row counts, a signed completeness attestation through the reviewed manifest hash, and its ordered key file. Only normalized SHA-256 keys with exact scoped `partition`, `kind` and sequential ordinal are accepted. There is no field for native text or labels. Reject missing reviewed attestations, wrong source hashes, alternate scope/chosen role names, unordered sections/rows, duplicate normalized keys within a role, extra files, absolute paths, traversal or symlinks. `official_origin` keys must refer to an independently authenticated author origin in QuaRTz's own released namespace. Similar generic IDs from another publisher have no origin link. Reviews and key production stay separate from this audit. A claim of completeness in a supplied lock remains scoped to the authenticated extraction review.

The mandatory exact-clean scopes are paper examples, the earlier QASPER projection associated with the paper, source E311 ROPES train and development, the previously authorized exact SciQ keys, E252/E264 OpenBookQA keys, E297 original eQASC development, and the exact previously authorized E319 WIQA train-exclusion and development sources. The current stage contains none of those raw projections. It neither reacquires them nor treats a prior safe aggregate, title match, partial digest, or a missing WIQA scope as clean. A partially audited graph is only an available-scope diagnostic. An invalid supplied prior directory refuses the audit while the independently sealed ordinary source result remains intact.

The audit uses disjoint-set union and a separately implemented breadth-first bipartite traversal, with independent regex and character-lexer normalizations, sentence extraction and membership digests. It compares exact matching outputs before any aggregate release. Binding independence uses the conservative sentence graph. Report full exact and stemless exact separately. Remove complete components for any train connection or available prior-source intersection. Exact-clean requires all seven reviewed scopes, at least 24 remaining components, and effective component count of at least 12. For integer comparison use `N² >= 12 sum(component_size²)`; no labels, edit distance or model scores influence exclusion. The original publisher denominator stays 384 regardless of the exact-clean result.

Author-lineage verification is optional and requires a separately hash-pinned owner-local scheme review for the immutable source revision. Require exact same-partition original and flip IDs, equal parent ID and distinct question text. Without that review, emit only unresolved native flip lineage. This source-only stage never verifies opposite gold answers or admits a native flip metric. In the source phase, causal-panel admission and permission to score are always false.

## Replay

Verify E325_STAGE.sha256 with the externally supplied digest before any of the following commands. Paths are private absolute directories and output paths are fresh. The HEAD and acquisition commands below describe separate future contact only.

```sh
shasum -a 256 -c E325_STAGE.sha256
python3 -B fixture_e325.py

python3 -B transport_e325.py --stage-manifest-sha256 "$STAGE_PIN" head \
  --output "$OWNER_HEAD"

python3 -B transport_e325.py --stage-manifest-sha256 "$STAGE_PIN" acquire \
  --head-custody "$OWNER_HEAD" --head-receipt-sha256 "$HEAD_PIN" \
  --owner-local-body-phase-authorized --output "$OWNER_OBJECTS"

python3 -B materialize_e325.py --stage-manifest-sha256 "$STAGE_PIN" \
  --acquisition "$OWNER_OBJECTS" --acquisition-receipt-sha256 "$ACQ_PIN" \
  --output "$OWNER_VIEWS"

python3 -B audit_e325.py --stage-manifest-sha256 "$STAGE_PIN" \
  --materialized "$OWNER_VIEWS" --materialization-receipt-sha256 "$VIEW_PIN" \
  --output "$OWNER_AUDIT_SOURCE_RECEIPT"
```

Use `--prior OWNER_PRIORS --prior-receipt-sha256 PRIOR_LOCK_PIN` only for the authenticated exact scopes present. Passing no prior option is valid for an ordinary source result and withholds exact-clean independence. No publisher request, native label decoding, cluster computation or source transfer was performed in preparing this stage.

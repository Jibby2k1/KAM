# MAVEN-Arg publisher admission and bounded census

The nominated source is version **1.0**, labeled **train.jsonl** only. The publisher's GitHub repository is `THU-KEG/MAVEN-Argument`, numeric repository ID `691915792`. The inspected `main` revision is `b2672448a933510c815f45322ced6226a3ffef9e` (2024-03-12), with README blob `81a1737c01e571ee1c3235e2b44bc9932dfd7e6a`. The publisher commit explicitly replaces the earlier v1.0 cloud objects. The current IDs are Google Drive `1JmSbAimW4STxp0eqsCfN_JE9MAfCy4hB` and Tsinghua Cloud `8b3e416fb264400c8a9b`. The project has no GitHub release asset. A read-only metadata call on the publisher-linked Drive object verified `MAVEN-Arg.zip`, ZIP MIME type, **33,611,154** bytes, SHA-256 `d535cee2ea29293e5f20339a851be021328197a1b3148dc771510324f7ec53f1`, MD5 `bad1897f7afb4c80c5f991a180c0d264`, and modified time `2024-03-12T21:33:33.065Z`. The service response did not include download permission or member metadata. The owner verified the ZIP separately, as recorded below. The documented logical members are `train.jsonl`, `valid.jsonl` and `test.jsonl`. Publisher test annotations remain behind the official scorer. [Publisher revision and replaced links](https://github.com/THU-KEG/MAVEN-Argument/commit/b2672448a933510c815f45322ced6226a3ffef9e) · [Pinned README and schema](https://github.com/THU-KEG/MAVEN-Argument/blob/b2672448a933510c815f45322ced6226a3ffef9e/README.md) · [Publisher-linked Drive ZIP](https://drive.google.com/file/d/1JmSbAimW4STxp0eqsCfN_JE9MAfCy4hB/view)

The paper's Ethical Considerations names CC BY-SA 4.0 for underlying MAVEN, GPLv3 for underlying MAVEN-ERE and CC BY-SA 3.0 for the original Wikipedia corpus. Its intended use explicitly includes researchers and practitioners training and evaluating event argument-extraction models with MAVEN-Arg. The text does not assign a separate license to the new MAVEN-Arg labels. The pinned repository also has no LICENSE or LICENSE.md. Interpret those facts as a research-use statement for the owner-only event-argument study, with redistribution of new annotations or rendered material kept pending any accompanying archive terms or explicit publisher clarification. If release terms differ from the documented intended research use or block the planned handling, stop that source rather than substitute an unpinned mirror. [Publisher paper, Ethical Considerations](https://aclanthology.org/2024.acl-long.224.pdf#page=9)

## Owner handoff before opening training values

The owner obtained the official ZIP and confirmed its outer SHA-256 and length. Its exact member is `train.jsonl`, **77,327,554** bytes, SHA-256 `a94f92c6ab509b58a8cab026d1984cf0b7095855a23e01f7e7d9c804e39a4761`. The owner found no archive license/terms entry. Validation and test contents remained unopened. This records the owner's transport verification, separate from the metadata-only check and invented census fixtures.

The publisher documentation and data bytes have different identities. An authorized owner can authenticate the pinned ZIP, inspect any companion terms, and extract only the uniquely named training member into a mode-0600 file. Record the digest and byte count of those exact member bytes. This census consumes the owner-only ZIP and extracted member on disk. It checks the outer ZIP hash, authenticates just the nominated member from inside the archive, and checks the extracted member before and after analysis. The other splits stay unopened. An unavailable owner-authority object or checksum leaves a metadata stop.

Supply an owner-only JSON source lock with exactly these keys. The digest fields require lowercase full SHA-256s and must be committed outside the census before any selected source article is qualified.

| Key | Value |
| --- | --- |
| `study` | `kam-maven-arg-native-role-capacity-v1` |
| `publisher_revision` | `b2672448a933510c815f45322ced6226a3ffef9e` |
| `publisher_version` | `1.0` |
| `publisher_object` | `google-drive:1JmSbAimW4STxp0eqsCfN_JE9MAfCy4hB` |
| `archive_filename`, `archive_bytes`, `archive_sha256` | `MAVEN-Arg.zip`, `33611154`, `d535cee2ea29293e5f20339a851be021328197a1b3148dc771510324f7ec53f1` |
| `train_member`, `train_bytes`, `train_sha256` | Exact member path ending in `train.jsonl`, length in bytes and digest |
| `intended_use_basis` | `acl-2024-ethical-considerations:event-argument-research` |
| `history_sha256` | Digest of the distinct owner-only reservations file |

The reservation JSON uses the same `study`, plus `fingerprints` with exactly `title`, `body`, `passage` arrays of unique SHA-256s, and `coverage` with `hotpotqa`, `twowiki`, `docred`, `wikisql`, and `ropes` each marked `complete`, `partial`, or `unavailable`. Fingerprints use NFKC, Unicode casefold, Unicode alphanumeric word extraction with underscore excluded, and a single-space join followed by SHA-256 of UTF-8. Full body is one fingerprint. Passage reservations cover normalized newline-separated source passages of at least 24 words and registered contiguous 24-word windows. Convert only exact visible historical authorities available to the owner. The aggregate discloses gaps per source. [Historical projection](HISTORY_PROJECTION.md)

## Census and go/no-go

The isolated metadata pass selects exactly 512 article IDs by salted SHA-256 order using `sha256(UTF8(study + ":article" + NUL + id))`, with a stable ID tie break. It examines only publisher IDs and titles for sampling and discards each parsed row during that pass. It qualifies only the selected rows and computes exact source span round trips against codepoint offsets. Inputs are bounded to 20,000 catalogue rows, 256 MiB of member bytes, 1 MiB per line and 1.2 million selected normalized words. Only a roster digest is released.

Each candidate family uses two noncoreferent publisher event instances of exactly the same ID/name event type and same exact role name. Both role links are singleton affirmative entity IDs. Different entity IDs, equal informative publisher types, unambiguous nonpronoun option surfaces, and distinct whole mentions are required. The render-readiness geometry also requires an exact byte-same trigger copy in separate punctuation-defined segments, no complete answer surface in the shared role/trigger text, and options within one normalized word of each other. These word/segment rules count eligibility for the structural pilot. They do not attest tokenizer parity, grammar, or semantic sufficiency.

The query-only diagnostic removes marker location. The literal trigger and role string and fixed option pair are then identical across opposite labels. A deterministic choice has at most one correct view for each two-anchor family. Article-only candidate order, count and length controls are reported, alongside per-anchor nearest mention and sole same-segment mention. A hard case misses strict both-anchor success for **both** local heuristics, including abstentions at ties. No labels are generated from a heuristic. Selection among admissible families follows fixed event and role ordering.

The primary graph merges exact normalized title/body/paragraph matches and document five-word-shingle Jaccard of at least 0.65. The adverse graph also merges titles sharing a parenthetical-stripped topic, exact repeated contiguous 24-word passages, and identical option-surface pairs. All 512 articles can connect components, including rows without an eligible family. Any exact historical title/body/passage hit removes its complete component. Graph closure is bounded to the selected development census and registered historical projections. A future held screen needs a new complete overlap check with all prior source commitments.

Freeze this development decision before source values are analyzed: **at least 32** qualified independent adverse components, including **at least 12** hard adverse components. If either threshold misses, publish only the capacity stop; do not replace source rows, lower the threshold, or open validation or test here. A pass authorizes a separately frozen 24-family blind witness review, with proposed minima 18/24 confirmed and eight nontrivial witnesses. It is not a model or natural-language qualification.

~~~sh
python3.11 -B fixture_census_maven.py
python3.11 -B census_maven.py --archive OWNER_MAVEN_ZIP --train OWNER_TRAIN_JSONL \
  --source-lock OWNER_LOCK_JSON --source-lock-sha256 PINNED_SHA256 \
  --history OWNER_HISTORY_JSON --out NEW_OUTPUT.safe.json
~~~

Only the invented fixture was run. It verifies the 512-from-520 immutable ordering, typed paired-positive and trigger checks, query-marginal safeguards, within-document nuisance geometry, adverse topic/passage clustering, history propagation, and corrupt source and span rejection. The ZIP fixture verifies that only the training member is opened and that a bad expanded-member digest stops before census.

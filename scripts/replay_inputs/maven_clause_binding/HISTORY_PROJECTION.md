# Historical footprint projection for MAVEN-Arg development

This owner-only stage excludes recoverable KAM source footprints before the new 512-article MAVEN source census. It preserves the original HotpotQA and 2Wiki reservation authorities and formats and writes an independent aggregate accounting of each projection. Coverage is partial at the dataset level, including when an individual known role is authenticated exactly. The available roles can support a bounded development preflight. An independent held claim needs a separate history audit.

## Exact historical fields

| Source | Fields used | Scope |
| --- | --- | --- |
| 2Wiki old and supplement | Original historical ID and normalized question memberships from 115 older and 19 supplemental pinned artifacts. Publisher matches supply each original context title and joined sentence body. | Replay exact previously exposed publisher dev rows and legacy train scope from the old qualification before adding supplemental contents. No new test roster or scored data is produced. |
| 2Wiki explicit materialized roles | All paragraph titles and bodies in the original 64 fit cases. Archived `earlier`, `gold` and `foil` titles and bodies, plus explicitly archived carrier/filler titles and bodies. | Retains the original displayed roles directly. Two retained underlying MuSiQue archives are projected as additional known history, outside the named 2Wiki counts. |
| HotpotQA publisher train join | Original portable salted ID/title hashes and verified additions. A title hit supplies only that title. An exact historical publisher ID hit supplies all context titles and joined sentence bodies. | Stream both official train shards. Report unmatched authority IDs and titles and leave their unknown bodies unprojected. |
| HotpotQA exact archived displayed roles | 192 live-token cases with three byte-exact title-prefixed passages each. Long-context archived role bodies and fillers when present in the pinned supplement. | Body extraction uses the authored `title + ". "` prefix, and the named roles retain the original archive digests. |
| DocRED, WikiSQL, ROPES | Optional exact typed title, body and passage fingerprint lists plus independent source authority SHA-256s. | Mark unavailable when omitted and partial when supplied. Missing authority is not reconstructed from benchmark names or scores. |

The owner bank contains sorted unique hashes in the existing MAVEN `title`, `body`, and `passage` arrays. Projection normalizes case, Unicode and word boundaries exactly as the census. The passage bank includes newline-separated normalized passages of at least 24 words and 24-word windows starting at offsets 0, 12, 24, and so on, plus the final full window. The census compares all contiguous 24-word windows of each new article against those registered windows. Hashed repeats connect candidate articles through its normal graph. A direct historical match removes the full connected component. Exact replay, observed excerpt coverage, and unknown earlier reuse are reported separately. The new report does not certify aliases, paraphrased Wikipedia reuse, all project history, or backbone pretraining.

## Owner-only HPG staging

Use separate private stage and output directories with mode 0700. Stage `census_maven.py`, `fixture_census_maven.py`, `project_maven_history.py`, `fixture_project_maven_history.py`, and `stage_maven_history.sbatch` with a pinned `SOURCE.sha256`. Both producer calls can run in parallel. They need Python 3.11 and PyArrow from the existing HPG `/blue/uf-dsi/$USER/venvs/kam` environment, CPU only. Budget an initial 2 CPUs, 8 GiB RAM and 30 minutes per producer. The 2Wiki branch scans one dev and two historical train passes and authenticates its two archived authority lists. The Hotpot branch reads two 165–166 MB Parquet shards in separate title and selected-body passes. Generate no estimates about actual runtime before the first owner run.

The `TWO_STAGE` directory is the exact existing 2Wiki source packet directory containing the old private ledgers and helper. The projector pins its `source_capacity.py` and three imports in `scripts/replay_inputs/llama_score_geometry_commission/`: `qualify_cross_source_fit.py`, `qualify_cached_musique.py` and `qualify_musique.py`. The `TITLE_STAGE` directory is the previously authenticated HotpotQA title-expansion stage containing both listed portable sheets. Use existing exact paths and retain both old stages in place. The worker verifies source bytes independently of location. HPG account/QOS selection remains with the project owner.

~~~sh
ROOT=/blue/uf-dsi/$USER
HISTORICAL_2WIKI=$ROOT/kam_cross_source_2wiki_publisher_v2

sbatch stage_maven_history.sbatch "$STAGE" "$SOURCE_MANIFEST_SHA" twowiki \
  --twowiki-helper "$TWO_STAGE/source_capacity.py" --twowiki-repo "$TWO_STAGE" \
  --twowiki-train "$HISTORICAL_2WIKI/2wiki-train.parquet" \
  --twowiki-dev "/blue/bala1s/$USER/kam_nonlinear_natural/cross_dataset_wikipedia_v1/twowiki.parquet" \
  --twowiki-receipt "$HISTORICAL_2WIKI/qualification.safe.json" \
  --twowiki-old "$TWO_STAGE/old-reservations.private.json" \
  --twowiki-supplement "$TWO_STAGE/supplement-reservations.private.json" \
  --part-out "$OUT/twowiki.private.json"

sbatch stage_maven_history.sbatch "$STAGE" "$SOURCE_MANIFEST_SHA" hotpot \
  --hotpot-base "$TITLE_STAGE/portable-reservations.private.json" \
  --hotpot-additions "$TITLE_STAGE/expanded-additions.private.json" \
  --hotpot-0 "/blue/bala1s/$USER/kam_long_hotpot_transfer_nov28_v1/hotpot-train-0.parquet" \
  --hotpot-1 "$ROOT/kam_hotpot_evidence_token_source_v1/hotpot-train-1.parquet" \
  --part-out "$OUT/hotpot.private.json"
~~~

After both isolated producers succeed, independently record each output SHA-256. Only the owner merge consumes their footprint arrays. Its aggregate output includes coverage by source, pinned upstream authorities, exact join counts, and fingerprint counts. Optional `--optional DATASET OWNER_PROJECTION SHA256` accepts a private JSON object with `study` equal to `kam-maven-arg-history-projection-v1`, `dataset` equal to one of the three optional source keys, `authorities_sha256` as a list of the pinned source authorities, and `fingerprints` with the three typed hash arrays. It does not infer missing footprints.

~~~sh
python -B project_maven_history.py combine \
  --twowiki-part "$OUT/twowiki.private.json" --twowiki-part-sha256 "$TWOWIKI_PART_SHA" \
  --hotpot-part "$OUT/hotpot.private.json" --hotpot-part-sha256 "$HOTPOT_PART_SHA" \
  --history-out "$OUT/known-kam-history.private.json" \
  --safe-out "$OUT/history-coverage.safe.json"
~~~

Name the owner history SHA-256 in the future MAVEN source lock. Use only the safe coverage file for a project report. Keep the footprint parts, normalized identities, old manifests, and internal source role history hidden. The generated fixture uses a real PyArrow writer and tests disjoint ID versus title admission, immutable archive-snapshot matching, paragraph and window normalization, unavailable optional coverage, SHA tampering, and rejection of unexpected nonnumeric payloads in safe fields.

# Owner-only model-assisted MAVEN witness packets

The [frozen witness protocol](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/maven_clause_binding/WITNESS_PROTOCOL.md) specifies a controlled check of source grounding on the existing 512 publisher-train articles. The owner sealer authenticates that protocol, the original safe capacity receipt, and the exact parent census implementation. It verifies the archive-to-training-member digest and owner history, reruns the entire previous aggregate, and requires every replayed field to match its original value.

The original census script stays byte-identical. The sealer executes a private copy of its authenticated syntax tree with three local observation calls. These observe admitted positive pairs, the resolved adverse-component graph, and the source catalogue. The calls add no eligibility logic. The forward source candidates and aggregates are unchanged. The generated fixture compares the original and observed census outputs exactly before inspecting the new blind view geometry.

## Selection and custody

There are **31** eligible adverse components with a hard pair and **52** other eligible components. Rank complete components in each stratum by SHA-256 of the literal UTF-8 domain `kam-maven-clause-witness-v1:component:` followed by the canonical JSON array of sorted, complete publisher document IDs and a final newline. Select the first **12** per stratum. Choose one admissible pair per component by the independent `within-component` hash followed by the stable source tuple of document, two event IDs and exact role. In the hard stratum only hard pairs are candidates. Hard status comes from the frozen source heuristics. Groups are maintained across all four answer views and reviewer decisions.

The same 32 secret owner bytes and source authority reproduce both independent packets exactly. The secret HMAC chooses a first option order independently per reviewer and anchor, assigns a unique opaque request ID across both tapes, and shuffles the views so reviewers receive no source IDs, strata or view grouping.

- `reviewer-llama/wire.private.json` and `reviewer-smol/wire.private.json` each contain **96** rows, namely **24 cases × 2 publisher-positive anchor occurrences × 2 complementary option orders**. The wire schema is `{study, protocol_sha256, rows}`. Each row has `{request_id, article, anchor, event_type, role, options}`. The exact full article is reused and both candidate strings stay fixed. The anchor is an end-exclusive UTF-8 byte extent that exactly decodes to the annotated source trigger occurrence.
- `scorer/key.private.json` retains private original component and document IDs, original event IDs/types, publisher-linked entity IDs and mention spans, the physical geometry and heuristic summaries, source article digests, and opaque request-to-case/anchor/order→gold choice mapping.
- `manifest.safe.json` binds both wires and the owner grading sheet, discloses enrolled counts and confirmation of byte-level parity, and contains no case records. Source and outcome rows remain on the owner filesystem. Every handoff file has mode 0600 and the complete package requires an owner-only parent.

The neutral marker renders as `<<EVENT>>` immediately before and `<</EVENT>>` immediately after the exact source bytes. Before tokenization, the sealer verifies that the marker-stripped article plus fixed event type, role and displayed options has identical bytes for the two opposite targets at either option ordering. The worker is responsible for its pinned tokenizer, untruncated length cap, unique rendered marker and exact visible token-span admission. Collision, token budget, unavailable view or doubtful output remains a miss on the original denominator. The sealer never replaces a selected family.

## Reading and scope

Use the frozen HPG-permitted Llama 3 8B Instruct and SmolLM2 1.7B Instruct as separate text reviewers. Both receive one opaque row at a time under their separately frozen blind prompt variants. Separate development-generated format examples can exercise short JSON responses and abstention, with no source-derived examples in the prompt. Use fixed deterministic decoding. The owner verifies that chosen-option results agree with the publisher entity in both answer orders and both anchors. Grounding uses exact quotes from the unchanged article with unique locations covering the marked trigger and a documented selected entity mention. Output parsing failures, ambiguity, collisions, insufficient quotes, unavailable layouts and length failures must stay separate in the audit. These are model-assisted witness checks and measure agreement and verifiable evidence placement for these enrolled questions.

The registered owner gate is **18/24** strict families across both reviewers, including **8/12** hard families. Primary counts retain whole families and both reviewers. A pass defines a development geometry for planning a separately frozen experiment. A failed or missed case does not provide a new reason to resample. A future human check can preserve the same blind packet shape, use two independently adjudicating readers with a structured reason and optional abstention, and add independently chosen negative cases and criterion calibration. Report disagreement and the adjudicated outcome. That human lane is independent of this bounded model-assisted qualification.

Owner-only command after the two source authorities authenticate:

~~~sh
python -B seal_maven_panel.py --archive OWNER_MAVEN_ZIP --train OWNER_TRAIN_JSONL \
  --source-lock OWNER_SOURCE_LOCK --history OWNER_HISTORY \
  --capacity-receipt PINNED_CAPACITY_SAFE_JSON \
  --protocol WITNESS_PROTOCOL.md \
  --protocol-sha256 acf3628e90c893f9fb27e4682a5df577b2c66a453451a7a6925235724c45233f \
  --blind-key OWNER_32_SECRET_BYTES --out NEW_MODE0700_PARENT/NEW_PACKETS
~~~

Run the same command into two separate owner-only directories and compare the checksums before a reader receives its wire. The independent blind-key file and raw wires stay private. Only invented inputs were used to test the sealer.

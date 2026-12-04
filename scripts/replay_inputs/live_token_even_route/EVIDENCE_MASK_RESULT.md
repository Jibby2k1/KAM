# Exact evidence masks for the archived HotpotQA panel

Both answer orders of all **192 archived questions** reproduced their exact token words. Every one of the **384 presentations** has tagged support tokens in both the earlier bridge and the gold endpoint. The two independent scans produced identical safe receipts and identical private masks. [Safe source receipt](evidence-token-tags.safe.json) · [Source method](EVIDENCE_WEIGHT_REPLAY.md)

| Role | Questions with admitted evidence in both orders | Fully visible author support sentences | Admitted tokens across presentations | Tokens at boundaries omitted |
| --- | ---: | ---: | ---: | ---: |
| Earlier bridge | 192/192 | 235 | 16,352 | 344 |
| Gold endpoint | 192/192 | 235 | 17,644 | 442 |

The normal 256-token document limit truncates some material in seven bridge documents and two gold documents. All marked supporting sentences in these two roles remain visible. The count of admitted tokens excludes any tokenizer word that crosses a supporting-sentence boundary. Sentence coverage counts each question once. Token counts include both mirrored prompts.

Source checks bind the two publisher shards, the original prepared input and retrieval manifests, and the exact Llama tokenizer and chat template. The masks keep only sparse source-role positions and a digest of each original presentation. Their next use is identifying which selected values are reachable through author-labeled text positions. Causal claims about the semantic content of a contextual value still require intervention. [Pinned first publisher shard](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00000-of-00002.parquet) · [Pinned second publisher shard](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00001-of-00002.parquet)

The first HPG package omitted the protocol document and stopped while constructing the receipt. The two verified source-only jobs `54099846` and `54099847` then used the same source, masks, and qualification rules, finishing in 30 seconds each. The safe SHA-256 is `522894055a1028137fe90322b6cf310d2d07dd31411edc4e054dd64dd39c9f0f`. The worker inputs remain private. [Reproduction script](evidence_token_tags.sbatch) · [Frozen native observation](WEIGHT_OBSERVATION_PROTOCOL.md)

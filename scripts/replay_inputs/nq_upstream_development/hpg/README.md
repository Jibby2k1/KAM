# Stage the Natural Questions development replay

The [prospective development protocol](../PROTOCOL.md) uses the immutable 56-article witness-edit archive. The owner reconstructs only its registered development cases. The separately pinned publisher inputs come from the exact Hugging Face `dev` directory and revision recorded in the study. The acquisition script checks public file size and SHA-256 before making the file available. [Source acquisition](acquire_sources.sbatch)

The source stage runs on CPU. Make a new owner-only stage and place `PROTOCOL.md`, `issue.sbatch`, `issue_nq_capsule.py`, and `fixture_issue_nq_capsule.py` in its root. Put the exact original Natural Questions, QASPER, and tokenizer dependency modules listed in the stage manifest under `legacy/`. [Exact issuer stage source hashes](issuer-stage-manifest.txt) Compute the manifest digests before opening any publisher examples. The issuer uses the original archive, pinned tokenizer and public Parquets in their existing HPG directories. It never copies their content outside HPG. [Owner issuer](../issuer/issue_nq_capsule.py) · [Invented casing and prompt fixture](../issuer/fixture_issue_nq_capsule.py)

    sbatch [CPU settings] issue.sbatch "$SOURCE_MANIFEST_SHA" "$PROTOCOL_SHA"

A passing aggregate receipt provides the digest of the worker's private capsule. If the source gate stops, the CPU job intentionally exits with code 3 and writes an aggregate reason census. No worker capsule is written in that case. The GPU stage authenticates the independently recorded capsule bytes before starting the matched development checkpoints.

The GPU stock stage reuses the exact archived-native Llama code, model identity, fit receipts and weights. The worker saves only native row captures and the three registered fixed-target scores for later owner verification. Each fit first takes its own width-extreme canary, then receives the independent canary and wire SHA-256 commitments.

    sbatch --array=INDEX [one RTX setting] stock.sbatch canary "$NATIVE_SOURCE_SHA" "$PROTOCOL_SHA" "$WIRE_SHA"
    sbatch --array=INDEX [one RTX setting] stock.sbatch stock "$NATIVE_SOURCE_SHA" "$PROTOCOL_SHA" "$WIRE_SHA" "$CANARY_SHA"

Map indices 0–2 to seeds 731201, 731211, and 731221. The owner review accepts the three completed stock job numbers and their exact execution receipt hashes. It releases a signed aggregate and writes private continuation plans only when the development score and the physical matching gates both pass. [GPU launcher](stock.sbatch) · [Native stage source hashes](native-stage-manifest.txt) · [Owner review](review.sbatch)

# E334 renderer and reader handoff

The frozen protocol and generated fixture plan hashes remain unchanged. The stage binds the E338 publisher object pair, transport and source/census receipts, independent author-order seal and label-free view. The reader takes only the exact token wire and its receipt. The terminal bindings and field names are implemented in common_e334.py and read_e334.py.

Run the local generated suites without publisher row bytes or model weights:

    python3 -B fixture_reader_e334.py

For a separately authorized owner-local renderer, invoke render_e334.py with the published safe E338 stage, acquisition/materialization/source audit/order review receipt paths, and the exact validation-reader.private.jsonl path. The flags match these exact roles:

| Flag | Value |
|---|---|
| --source-stage | E338 stage-v1 |
| --acquisition | E338 owner-objects-v1/acquisition-safe.json |
| --materialization | E338 owner-views-v1/materialization-safe.json |
| --source-audit | E338 owner-audit-v1/source-audit.safe.json |
| --order-review | E338 owner-audit-v1/independent-order.safe.json |
| --order-review-sha256 | bce0e22570050ca8c04231c3fd4e53166ce581ef85056953d81450a320dea1a4 |
| --reader | E338 owner-views-v1/validation-reader.private.jsonl |
| --tokenizer | The exact E314 tokenizer's model directory containing the four frozen assets |
| --output | A fresh owner-only inference directory |
| --authorization | owner-local-e334-render-only |

The command prints only the exact reader-receipt SHA-256. Its output directory contains reader-receipt.json and blind-wire.json. The authorized compute reader needs precisely these files. All reader data stays within its authorized role. Native tokenizer admission and the GPU gates remain unmeasured on this stage.

The Slurm launcher supports core positionals stage, exact E334_READER.sha256 digest, E314 stage, model root, blind inference root, reader receipt SHA-256, work root. It uses the frozen non-Bala GPU, wall limit, and at most two reserved array tasks. The parent operator checks concurrent reservations and receives separate authority before submission. No results are sealed if a model fails application bounds, exact generated preflight, or the first native batch repeat at any occupied width.

The final reader timing arrays count real batches only. Each width's first native batch is repeated for parity, with measured repeat overhead included in total application wall time and its projected allowance. GPU raw BF16 logits are widened before JSON and before any difference. Reported conditional probabilities remain a grader concern. No actual source data, labels, original row IDs, model artifacts or GPU work were accessed while building this stage.

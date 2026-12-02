# E458 source-only handoff

The selected raw URL is:

```text
https://huggingface.co/datasets/MMDocIR/MMDocIR_Evaluation_Dataset/raw/bdcb36ecb3eee73667180ee3fb24fe433f6dd2a4/MMDocIR_annotations.jsonl
```

The no-body publisher HEAD verified HTTP 200, revision `bdcb36ecb3eee73667180ee3fb24fe433f6dd2a4`, 770,337 bytes and strong ETag `28a442c4b30009de689edd41b856f7bd49453e16`. The source lock is `PUBLISHER_METADATA_E458.safe.json`. No payload transfer ran during development.

Use Python 3.10 or newer. The generated replay needs only the standard library and no network.

```sh
shasum -a 256 -c E458_ANNOTATION_STAGE.sha256
python3 -B fixture_e458.py | cmp - GENERATED_ANNOTATION_E458.safe.json
```

After the owner separately authorizes acquisition, run this **one-object** transfer. Use a fresh canonical absolute path under owner storage. The transfer sends one HTTPS GET, enables no redirect and expires at 35 seconds. It checks the exact content length, immutable revision, media type and Git blob. It reads at most 770,338 bytes including an overrun detection byte and keeps the authenticated 770,337-byte body. A mismatch fails closed with no automatic retry. The new owner directory and all files use modes 0700/0600. This command is the entire authorized wire scope.

```sh
python3 -B fetch_e458.py --stage-sha256 "$E458_ANNOTATION_STAGE_SHA" --output "$NEW_OWNER_CAPTURE"
python3 -B qualify_e458.py --stage-sha256 "$E458_ANNOTATION_STAGE_SHA" \
  --annotation "$NEW_OWNER_CAPTURE/annotation.private.jsonl" \
  --transfer-headers "$NEW_OWNER_CAPTURE/transfer-headers.private.txt" \
  --output "$NEW_PHASE1_SAFE_AGGREGATE"
```

Transfer writes a canonical envelope with only the response headers binding this object. The qualifier independently rechecks its exact length and Git blob. For manual acquisition the verifier accepts the same raw response boundary with one HTTP 200 and the same binding headers. The commands print only a safe digest or a fixed error. The safe capacity aggregate distinguishes provisional ordinary/strong upper bounds from unknown geometry or role rights. The current code contains no code path to fetch a document carrier.

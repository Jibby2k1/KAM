# E154 count-only publication recipe

Use the complete local grade and its independently recorded SHA-256 from the existing run. The receipt builder keeps only registered scalar scores and counts, paired width-specific intervals, exact identities, admission timing, and digest commitments. It never opens a prompt, reference, continuation, or raw score file. An aggregate of a failed measured gate supplies timing evidence alone. Incomplete held runs require a separate terminal status and do not supply quality.

```sh
python3 -B pack_public.py --fixture
python3 -B pack_public.py --mode complete --result "$GRADED_AGGREGATE" \
  --sha256 "$EXPECTED_AGGREGATE_SHA" --job "$JOB_ID" --output "$NEW_SAFE_RECEIPT"
```

For a completed timing-only stop, use `--mode timing-stop` with the exact timing-admission receipt and its recorded hash. A successful timing gate cannot be published through that mode. Read the independently verified scheduler record separately. The allowlisted receipt links the prior source panel admission and stage lock by digest. Link the existing source qualification, the registered launcher and the [pinned NVIDIA source](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) from the report. Keep the original blind, gold and generated continuations out of the release. The 4K and 8K panels use independent draws and the score is for this single legacy task.

# Texas propagation blind worker custody

The seven-file score manifest is `a77910fefc6c848a6ba8b9b95c35c953adb27724657c68f1771dd7a292f4df81`. The wrapper is `ce2bcd968ecca14bcb0c75c2aeeac6737fb96833e5c2ad2c8e8c67a9eb74acb5`. The propagation prospect is `023d105c55c99d89c266ca2f998c2a952d7e3e785b81ee65c6d2c213cfe6fa2b`.

Choose a new owner-mode stage under `/blue/uf-dsi/$USER/kam_texas_propagation_native_v1.*` and make its `logs`, `results` and `propagation-worker` directories mode 0700. Transfer the exact manifest and its committed source files. Keep both original and fresh protected source roles in their source stage. Inside HPG, install only the blind input and safe issuance from the verified completed CPU stage, then check both copied files. The model worker repository needs only these two copies.

```bash
source_role=/blue/uf-dsi/$USER/kam_texas_propagation_source_v1.rbPKaJDb/results/texas-propagation-source-54269179
blind_dir=$stage/propagation-worker
issuance_pin=887d6a9acaeae1a6791d8b98c3daea79545d2ad19fdacf162c44deac05e8bb99
wire_pin=59bdaa07e3dd30cf78b2830b47da1fc4be1da98e3a5b65da337a6d90ade2d222

printf '%s  %s\n' "$issuance_pin" "$source_role/issuance.safe.json" \
  "$wire_pin" "$source_role/propagation-worker/wire.private.json" | sha256sum --strict --quiet -c
install -m 600 "$source_role/issuance.safe.json" "$blind_dir/issuance.safe.json"
install -m 600 "$source_role/propagation-worker/wire.private.json" "$blind_dir/wire.private.json"
printf '%s  %s\n' "$issuance_pin" "$blind_dir/issuance.safe.json" \
  "$wire_pin" "$blind_dir/wire.private.json" | sha256sum --strict --quiet -c
```

After publication and authorization, submit the three preassigned tasks on a verified non-Bala RTX PRO 6000 allocation, with one GPU per task. A throttle of one or two may be used without changing any assigned county or result. Allow 25 minutes per task for both state copies and native checks.

```bash
cd "$stage"
sbatch --parsable --partition=hpg-rtx6000 --account="$score_account" --qos="$score_qos" \
  --array=0-2%1 --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:25:00 \
  --job-name=kam-texas-propagation --output=logs/propagation-%A-%a.log --error=logs/propagation-%A-%a.err \
  propagation.sbatch a77910fefc6c848a6ba8b9b95c35c953adb27724657c68f1771dd7a292f4df81 \
  023d105c55c99d89c266ca2f998c2a952d7e3e785b81ee65c6d2c213cfe6fa2b \
  ce2bcd968ecca14bcb0c75c2aeeac6737fb96833e5c2ad2c8e8c67a9eb74acb5
```

The score wrapper runs invented fixtures before loading approved weights. Each array task exhaustively validates the same full blinded wire and then uses its two preassigned counties per printed row. All score rows stay owner-only. Each complete task writes a separate safe receipt and private tape under `results/propagation-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}`. Safe receipts expose no county, view, answer, hidden state or prediction scalar. The separately pinned CPU grader authenticates completion and all three tapes before reading the new owner key.

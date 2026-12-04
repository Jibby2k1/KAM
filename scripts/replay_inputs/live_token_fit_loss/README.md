# Replay the fixed training-probe comparison

The two top-four arms are evaluated at updates 64, 128, 192 and 256 on the same early training minibatches. Two disjoint token-window roles choose and verify a candidate equal-fit-loss comparison. The comparison distinguishes more optimization progress from more training exposure. Previously scored PG-19 and HotpotQA examples are downstream development references. [Frozen protocol](PROTOCOL.md)

Use Python 3.11 with NumPy and PyTorch for the generated layout, metric and reducer fixtures. Regenerate the training authority from the exact public outcome archive with `fit_probe_layout.py --archive FILE --out FILE` and check its SHA-256 against `AUTHORITY_SHA256`. The GPU stage uses the small authority and the authenticated original training records. [Authority](fit-authority.json)

On HiPerGator, place the protocol, authority, launcher, layout module, worker and the two native fixtures in an owner-only deployment directory and seal their `SOURCE.sha256`. The CPU stage validates all three fit exposure histories and binds the two fixed probe roles. The GPU canary replays the role endpoints with the original model and all eight adapter states and emits only fidelity. After the canary passes, run one GPU worker per fit seed.

The launcher uses `EVALUATOR.sha256` from the earlier HotpotQA observation stage to authenticate the archived source. Rebuild the manifest by hashing `eval_kam_live_token_factorial.py`, `kam_live_token_factorial.py` and `prepare_kam_live_transfer.py` in that order from the repository’s `scripts` directory. The manifest SHA-256 is `a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2`. [Existing native stage](../live_token_even_route/weight_observation.sbatch)

```sh
layout=$(sbatch --parsable --partition=hpg-default --account=uf-dsi --qos=uf-dsi \
  --cpus-per-task=4 --mem=12G --time=00:06:00 fit_probe.sbatch "$STAGE" layout)
gpu=(--partition=hpg-rtx6000 --gres=gpu:rtx_pro_6000:1 --cpus-per-task=4 --mem=48G)
canary=$(sbatch --parsable "${gpu[@]}" --account=uf-dsi --qos=uf-dsi --time=00:06:00 \
  --dependency="afterok:$layout" --kill-on-invalid-dep=yes fit_probe.sbatch "$STAGE" canary)
sbatch "${gpu[@]}" --account=joel.harley --qos=joel.harley --time=00:12:00 \
  --dependency="afterok:$canary" --kill-on-invalid-dep=yes --array=0-2%2 fit_probe.sbatch "$STAGE" full
```

Verify the Slurm account and terminal state of all four GPU allocations. Seal the layout, canary and three fixed-fit receipt bytes before reading score summaries. Pass their independent SHA-256 digests and raw job IDs to `reduce_fit_probe.py` via `--layout FILE SHA`, `--canary FILE SHA JOB` and `--fit SEED FILE SHA JOB`. The published report can include fixed-seed trajectories and verification intervals without exposing any input tokens or window indices. [Reducer](reduce_fit_probe.py)

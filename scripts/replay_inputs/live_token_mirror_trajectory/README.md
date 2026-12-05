# Archived answer-order trajectory

The authenticated public archive supplies 192 mirrored questions at every saved age of the twelve matched live-token fits. For each pair compute the mean correct-answer margin and absolute half-gap. Strict accuracy thresholds their difference at zero, counting a tie as failure. The pooled report includes all, linked and unlinked questions, three fixed seed values per contrast, and shared whole-question bootstrap estimates. The two-factor accuracy accounting averages each substitution’s change in strict accuracy across both replacement orders.

Run from the repository root with NumPy 2.4.6 and Matplotlib 3.11.2.

```sh
root=scripts/replay_inputs/live_token_mirror_trajectory
python -B "$root/analyze.py" results/general_benchmarks_live_token/outcomes.json.gz | diff -u "$root/aggregate.safe.json" -
python -B "$root/plot.py" "$root/aggregate.safe.json" /tmp/live-token-mirror-trajectory
```

The output publishes pooled metrics only. The [analysis and figure](../../../docs/research/LIVE_TOKEN_MIRROR_TRAJECTORY.md) explain the study scope and the separate causal follow-up.

# Bounded byte memory lookup

The original bounded store scans the aligned rows in order. Both experimental locators use the same allocation and serialized record bytes. The full-buffer candidate searches for the whole padded key and checks alignment. The short-key candidate searches for the actual key span, then checks alignment and every byte of the complete key. Both are tested on a forged unaligned occurrence. The short-key candidate also rejects a matching span with invalid padding.

Run the archival verifier and reconstruct the CPU stage from the repository root.

```bash
python3.11 -B scripts/replay_kam_bounded_key_lookup.py verify
python3.11 -B scripts/replay_kam_bounded_key_lookup.py prepare "$NEW_WORK_DIRECTORY"
```

The reconstructed stage has the exact sources and protocol used for CPU job 53645852. Matching digests cover the source files, both generated timing files, and the runtime receipt. Repeating the benchmark produces fresh timings. It should reproduce the registered operator and state equality checks.

The signed fit and development timing uses canonical writer inputs from the Debian source replay. Its fixed hash selector chooses 24 cases per phase, giving 120 views and 15,840 event comparisons per phase. It runs the same short-key locator with the same allocation and complete keys. The timing runner opens writer inputs only and records no source examples or model measurements. [Fit and development codec replay](../debian_revision_delete_v2/protocol.md)

```bash
PYTHONPATH=scripts/replay_inputs/bounded_lookup/short:scripts/replay_inputs/debian_revision_bounded_codec:scripts/replay_inputs/debian_revision_delete_v2 \
  python3.11 -B scripts/replay_inputs/bounded_lookup/natural_fit_development/run.py \
  "$MATERIALIZED_FIT_DEVELOPMENT" "$NEW_RECEIPT"
```

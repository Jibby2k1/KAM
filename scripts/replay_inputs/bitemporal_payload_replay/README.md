# Bitemporal payload capacity under delayed arrivals

Reuse the 192 Philadelphia Fed and 192 Eurostat histories, with 40 actual recorded values in each. Preserve the original issue ordering and separately simulate nonnegative arrival lags of 0, 2, 8 or 32 issue slots. Cross every issue prefix with each distinct simulated arrival cutoff and a preceding cutoff. The comparison uses typed original rows and the exact latest record passing both cutoffs. Recorded issue coordinates come from the archives. Arrival times are simulated. [Locked archive protocol](PROTOCOL.md) · [One-clock Fed](../temporal_payload_capacity/README.md) · [One-clock Eurostat](../eurostat_payload_capacity/README.md)

| Archive and maximum simulated lag | Mean exact two-clock rows | Added rows over one-clock runs | One-clock compression accuracy on known answers | Histories exact with eight rows |
| --- | ---: | ---: | ---: | ---: |
| Fed, 0 | 3.11 | 0.00 | 100.00% | 100.00% |
| Fed, 8 | 5.02 | 1.91 [1.80, 2.02] | 93.15% | 92.64% |
| Fed, 32 | 6.88 | 3.77 [3.57, 3.96] | 75.44% | 73.70% |
| Eurostat, 0 | 5.31 | 0.00 | 100.00% | 81.77% |
| Eurostat, 8 | 7.37 | 2.06 [1.93, 2.20] | 92.45% | 65.10% |
| Eurostat, 32 | 9.02 | 3.71 [3.51, 3.92] | 79.95% | 49.87% |

The columns aggregate eight paired simulated lags per history. The intervals resample observed quarters or months across their fixed archive and condition on the drawn simulations. At lag eight the one-clock rule loses **6.85** and **7.55** points on supported answers, while both added-row means miss the registered three-row floor. The exact two-clock selector reproduces every original payload and absence at every tested two-clock cutoff. Eight-row feasibility is a fraction of history–simulation pairs, such as **1,423/1,536** on the Fed panel at lag eight. [Full results, lag-two cohort and interval details](receipts/aggregate.json)

## Why the retained rows change

For issue prefix $i$ and a knowledge cutoff $k$, adding the new record changes the selected payload when it has arrived by $k$ and the previous prefix returned a different value or absence. Compare the full prefix with and without the last added record. Each record producing a change at any eligible cutoff is necessary because a selector that drops it must return the same answer for both issue prefixes. Keeping every changing record preserves all answers by induction over the issue prefixes. A late arrival can make two consecutive records with the same value independently necessary. [Checked covering and minimality proof](../bitemporal_payload_capacity_lean/README.md)

Maintain the previous prefix's payload as an ordered step function over knowledge time. At each issue, replace the tail starting from that record's arrival. The update changes an answer exactly when the old tail differs anywhere. The step function maintains only actual changes, so a binary search and the existence of a later breakpoint are enough to test whether that tail is already constant. Each appended breakpoint is removed at most once. The exact selector uses $O(n\log(1+n))$ time and $O(n)$ space for $n$ rows. [Implementation](compare.py) · [Timing protocol](TIMING.md)

All **22,621** subsets across **1,555** generated histories agree with the necessity rule. On the larger generated timing cells, the step-function and grid selectors return the same indices. At 4,096 rows the former uses **0.017–0.021×** the reference time, including setup and answer construction on one local arm64 CPU worker. [Exact timings](receipts/timing.json)

## Replay

With Python 3.11 and NumPy, obtain the exact archive inputs in the two linked parent packages. Keep the original workbooks private. Set `PYTHONPATH` to both package directories and the repository scripts. Replay with the original data and separate writable output.

```sh
pkg=scripts/replay_inputs/bitemporal_payload_replay
export PYTHONPATH="$PWD/scripts/replay_inputs/eurostat_payload_capacity:$PWD/scripts/replay_inputs/temporal_payload_capacity:$PWD/scripts:$PWD"
python3.11 -B "$pkg/compare.py" --fed "$WORKBOOKS" \
  --fed-manifest scripts/replay_inputs/temporal_payload_capacity/SOURCES.sha256 \
  --eurostat results/nonlinear_retrieval_natural/eurostat_vintages_v1/unemployment.json.gz --output "$REPLAY"
cmp "$pkg/receipts/aggregate.json" "$REPLAY"
python3.11 -B "$pkg/time_frontier.py" --output "$TIMING_REPLAY"
```

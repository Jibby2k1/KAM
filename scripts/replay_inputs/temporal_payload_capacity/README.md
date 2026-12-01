# Numeric and support capacity under one shared shortlist

Each cutoff asks about the same typed observation through a different historical edition. A shared shortlist retains original records before it learns which cutoff will be asked. At query time the reader returns the latest retained record issued by that cutoff. Each retained version may preserve the numeric value for several later versions. Its exact support identity matches only when it is the latest edition in the full archive.

On six pinned Philadelphia Fed Real-Time Data Set workbooks, two independent readers agreed on **81,022** finite cells. The source has 47 quarterly vintages per candidate address in the registered observation range, so the initial 64-record source stop triggered for every series. A separate 40-record follow-up froze its scope before the first shortlist comparison. It admits **192** histories with **7,680** eligible cutoffs and tests absence before the first cutoff on the same histories. The 40 finite records are contiguous in the selected material, so relative quarter and record-count weighting coincide. [64-record registration and timing](PROTOCOL.md) · [Source-capacity stop](receipts/width64-and-timing.json) · [40-record amendment](records40/PROTOCOL.md)

| Shared row cap per history | Optimal number exact | Same selector exact edition | Best possible exact edition | Evenly spaced rows, number exact |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 98.125% | 7.318% | 10.00% | 88.568% |
| 8 | 100.00% | 7.786% | 20.00% | 82.539% |
| 16 | 100.00% | 7.786% | 40.00% | 94.935% |
| 32 | 100.00% | 7.786% | 80.00% | 98.333% |
| 40 | 100.00% | 7.786% | 100.00% | 100.00% |

The eight-row threshold passes on all six series. The value-optimal solver retains **598** rows in total, about **3.11** per history. Its deterministic tie rule prefers fewer rows. An independent chronological pass recovers the same count by retaining each first value and subsequent change. All histories have at most **five** runs. Lean verifies that these starts are the unique minimum for this dense-cutoff exact-read problem. At the eight-row cap any selector has at most 20% exact support on the equal-weight cutoffs. The lower 7.786% is the measured support accuracy of the particular value-optimal selector. The evenly spaced comparator uses different, non-nested rows at different caps. [Full archive counts](receipts/width40.json) · [Run-start check](receipts/run-starts.json) · [Lean proof](../temporal_payload_runs_lean/README.md)

## Derive the numeric objective

For an ordered history with payload $v_i$, compare each cutoff's value with the latest retained row's value. If selected row $i$ lasts until the next retained row $j$, its segment has reward \(P_{v_i}(j)-P_{v_i}(i)\), where \(P_v(j)\) is the weighted number of occurrences of \(v\) strictly before \(j\). The dynamic program stores the best completed prefix score at each last retained row. Extending it to $j$ maximizes the previous score plus this segment reward over predecessors. The reference evaluates every such predecessor. The streaming solver adds each new predecessor to the best offset for its payload, increments that payload's prefix count, and updates one maximum-tree leaf. With $n$ rows, cap $k$, and $u$ distinct payloads, the transition cost goes from $O(kn^2)$ to $O(kn\log(1+u))$. Exact parent pointers recover the same chosen rows under the same tie rules.

The exhaustive generated check establishes **14,214** case-and-cap agreements with all original-row subsets tested in each case. It includes a return to an earlier value after an intervening change. Keeping only the first occurrence of each distinct value fails on that fixture. Support-optimal counts independently match the sum of the largest cutoff weights. [C++ solver](frontier.cpp) · [Exhaustive and archive graders](experiment.py)

| Generated history width | Optimized/reference time, 8 payloads | Optimized/reference time, 64 payloads |
| ---: | ---: | ---: |
| 128 | 0.254× | 0.381× |
| 512 | 0.089× | 0.135× |
| 2,048 | 0.028× | 0.040× |

Timing uses one local arm64 CPU worker, 12 inputs per shape, seven paired rounds with alternating order, and includes input conversion, allocation, optimization and row reconstruction. All timed rewards and selected indices match. The speed ratios compare two implementations of an offline finite value optimizer. The archive result uses known typed data and a fixed retrospective query panel. [Paired timings](receipts/width64-and-timing.json) · [Exact-support capacity theorem](../temporal_cutoff_shortlist_lean/README.md) · [Philadelphia Fed source](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history)

## Replay

The six original publisher workbooks stay outside the repository. Obtain the exact hashes in `SOURCES.sha256`, then build the unmodified C++ source and stage a separate 40-record replay. The expressions in the copy alter only the two named constants. The local macOS run used Apple clang 21.0.0 with its 26.5 SDK. The benchmark's timings vary with hardware and runtime.

```sh
package=scripts/replay_inputs/temporal_payload_capacity
clang++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -shared -fPIC "$package/frontier.cpp" -o "$LIB"
export PYTHONPATH="$PWD/scripts:$PWD"
python3.11 -B "$package/experiment.py" --library "$LIB" --source "$PRIVATE_WORKBOOKS" --timing --output "$INITIAL"
cp "$package/SOURCES.sha256" "$package/frontier.cpp" "$PRIVATE_REPLAY40/"
cp "$package/records40/PROTOCOL.md" "$PRIVATE_REPLAY40/"
sed -e 's/CAPS = (4, 8, 16, 32, 64)/CAPS = (4, 8, 16, 32, 40)/' \
    -e 's/WIDTH = 64/WIDTH = 40/' "$package/experiment.py" > "$PRIVATE_REPLAY40/experiment.py"
python3.11 -B "$PRIVATE_REPLAY40/experiment.py" --library "$LIB" --source "$PRIVATE_WORKBOOKS" --output "$REPLAY40"
cmp "$package/receipts/width40.json" "$REPLAY40"
```

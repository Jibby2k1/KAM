# Eurostat replication of historical shortlist capacity

The pinned Eurostat unemployment vintage release contributes **19,302** finite cells. Two independently implemented axis decoders match every exact typed date and decimal value. Freeze **192** distinct country–month histories from 2020–2022 across six countries, with 40 original records each. Compare one shared subset at every recorded cutoff using the same exact optimizer as the Philadelphia Fed study. A SQLite as-of read independently verifies every selected output. [Frozen protocol](PROTOCOL.md) · [Source archive](../../../results/nonlinear_retrieval_natural/eurostat_vintages_v1/unemployment.json.gz) · [Eurostat dataset](https://ec.europa.eu/eurostat/databrowser/view/ei_lm_m_vtg/default/table)

| Scope at cap eight | Numeric accuracy | Exact supporting edition | Best possible support with the same cap |
| --- | ---: | ---: | ---: |
| Every recorded cutoff equally weighted | 99.26% | 11.97% | 20.00% |
| Calendar-day-weighted sensitivity | 99.31% | 12.22% | 24.78% |

The first row measures **7,623/7,680** numeric and **919/7,680** exact support answers. Every country clears the registered 90% numeric threshold, with **97.19–100.00%**. **157/192** histories attain exact values at every recorded cutoff under the cap of eight. The other 35 require at least nine run starts, and the largest history needs **14**. All histories reach exact numeric recovery at cap 16. Thus strong pooled numeric retention extends to this source, with some differences in which histories fit the original exactness budget. [Aggregate and country breakdown](aggregate.json) · [Exact run-start theorem](../temporal_payload_runs_lean/README.md)

The elapsed-day sensitivity places more weight on longer visible versions. A positive observation represents a day in the closed interval from the first through the 40th displayed release. Before the first release, both the original and compressed lookup return absence for the generated cutoff. The comparison concerns already resolved typed archival records and a fixed retrospective query panel. [Philadelphia Fed comparison and solver build](../temporal_payload_capacity/README.md)

```sh
pkg=scripts/replay_inputs/eurostat_payload_capacity
export PYTHONPATH="$PWD/scripts/replay_inputs/temporal_payload_capacity:$PWD/scripts:$PWD"
python3.11 -B "$pkg/replay.py" \
  --source results/nonlinear_retrieval_natural/eurostat_vintages_v1/unemployment.json.gz \
  --library "$LIB" --output "$REPLAY"
cmp "$pkg/aggregate.json" "$REPLAY"
```

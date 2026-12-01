# When an observed revision makes an earlier row necessary

Two released ONS rows initially repeated their earlier-prefix answer, then became necessary after a later release changed that earlier prefix. One took one additional release and the other took two. Both occur in the 2026 block. Permanent discard at birth produces **3/1,568** wrong numeric outcomes, even for an oracle that identifies redundancy using the complete visible history at the moment of release. [Protocol](PROTOCOL.md) · [Replay aggregate](aggregate-v1.json)

| Policy | Wrong as-issued answers | Wrong retrospective answers | Rows available after the final releases |
| --- | ---: | ---: | ---: |
| Complete birth comparison with permanent discard | 3 | 3 | 117 |
| Retained-only, immediate discard | 3 | 3 | 117 |
| Retained-only, one later release in quarantine | 2 | 2 | 169 |
| Retained-only, two later releases in quarantine | 0 | 0 | 186 |
| Exact hot minimum with access to a complete cold archive | 0 | 0 | 119 hot rows |

These counts combine two separate six-release blocks covering four MGDP series. Quarantine counts include unpromoted records still buffered at the end. The exact hot reference has a separate complete cold copy. All incorrect outcomes in this comparison are wrong values. Absence and presence agree in every query. The two-release policy recovered every answer in these data. A source with longer gaps between publication and a later revision can exceed the observed quarantine. [ONS source replay and edition commitments](../ons_observed_vintages/REPLAY.md) · [Lean proof for a bounded knowledge horizon](../live_payload_retention_lean/README.md)

The fixed query roster uses all original row prefixes across the archived vintages. The irreversible policies examine only arrived current and retained rows, or the explicitly named complete birth comparator. A separate backward-scan reference evaluates every query. The generated fixture enumerates **37,324** horizon–history cases with ties and arrival-order reversals. The working replay reproduced the output byte for byte under a second Python hash seed.

Run `python3.11 -B replay.py --fixture` to reproduce the generated check. Run it with `--source` pointing to an authorized E165 replay folder and `--output` pointing to a new destination to reproduce the native comparison. The public bundle contains code, counts and commitments. Source data are from the Office for National Statistics under the Open Government Licence v3.0. [Publisher’s previous versions](https://www.ons.gov.uk/economy/grossdomesticproductgdp/datasets/gdpmonthlyestimateuktimeseriesdataset/current)

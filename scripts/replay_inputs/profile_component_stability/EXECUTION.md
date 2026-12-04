# Reproduce the connected-component comparison

Reuse the sealed HotpotQA and 2Wiki profile projections in their original owner directories. The loader authenticates the original projection stage and the four published recurrence and strain receipts. It independently recomputes both strain aggregates, including the old scales and pair errors. The component grade then uses the exact earlier fit/check halves and repeats the uniform pair-distance comparison for each of the 72 held comparisons. [Sources and estimands](PROTOCOL.md) · [Owner loader](owner_profiles.py) · [Grade](grade_h0.py)

Kruskal’s algorithm gives the finite merge levels and a labelled connection threshold for each pair. An independent minimax path calculation checks the same thresholds. The sorted differences and the direct integral over the component-count step functions agree exactly on the represented floating-point distances. Lean proves the edge-error bound for labelled connections by transporting a path to the other graph at a raised threshold. [Component calculation](h0_geometry.py) · [Checked path bound](formal/ConnectivityStability.lean) · [Axiom audit](formal/lean-axioms.txt)

For HPG, copy the pinned stage files into a separate owner-only directory with a SHA-256 manifest. Stage the original public receipts and code under these filenames in `authority/`.

| Filename | Exact repository source |
| --- | --- |
| `hotpot-strain.safe.json` | [HotpotQA strain aggregate](../hotpot_neighbor_recurrence/metric_strain/metric-strain.safe.json) |
| `hotpot-recurrence.safe.json` | [HotpotQA recurrence aggregate](../hotpot_neighbor_recurrence/recurrence.safe.json) |
| `hotpot-strain.md` | [HotpotQA strain protocol](../hotpot_neighbor_recurrence/metric_strain/PROSPECT.md) |
| `twowiki-strain.safe.json` | [2Wiki strain aggregate](../twowiki_neighbor_replication/metric_strain/metric-strain.safe.json) |
| `twowiki-recurrence.safe.json` | [2Wiki recurrence aggregate](../twowiki_neighbor_replication/recurrence.safe.json) |
| `twowiki-strain.md` | [2Wiki strain protocol](../twowiki_neighbor_replication/metric_strain/PROTOCOL.md) |
| `metric_strain.py` | [Original shared analysis](../hotpot_neighbor_recurrence/metric_strain/metric_strain.py) |
| `grade_metric_strain.py` | [Original HotpotQA grade](../hotpot_neighbor_recurrence/metric_strain/grade_metric_strain.py) |
| `grade_twowiki_strain.py` | [Original 2Wiki grade](../twowiki_neighbor_replication/metric_strain/grade_twowiki_strain.py) |
| `native_contract.py` | [Original runtime and file contract](../live_token_forward_geometry/native_contract.py) |

Submit `h0.sbatch STAGE_SHA` from within the stage on an eligible owner CPU allocation. When successful it writes one safe aggregate beneath the new release directory. The generated fixtures cover tied and distinct graphs, altered prior parity, both complete roles, and a full held fold replay. [Batch](h0.sbatch) · [Component fixtures](fixture_h0_geometry.py) · [Source fixture](fixture_owner_profiles.py) · [Grade fixture](fixture_grade_h0.py)

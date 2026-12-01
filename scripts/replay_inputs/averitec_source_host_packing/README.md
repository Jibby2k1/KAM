# AVeriTeC source-disjoint conflict roster

The frozen 69 archive-qualified training cases contain 256 eligible two-answer instances and 173 distinct choices after deduplicating pairs with the same resource footprint. Each usable choice takes one claim family and two distinct original source pages on different normalized hosts, with matching archive URLs under the original rules. Orientation assigns anonymous slots A and B by a fixed order. The publisher's verdict applies to the claim. Determining the stance of each source requires review. [Parent training metadata audit](../averitec_train_source_provenance/README.md) · [Publisher annotation schema](https://fever.ai/dataset/averitec.html)

| Constraints on the same frozen options | Exact capacity |
| --- | ---: |
| Selected hosts, pages and claim families each used once | **49** |
| All reported hosts and pages across each chosen claim used once | **43** |
| Selected pages and claim families each used once, with host reuse allowed | 53 |
| Primary constraints with the largest original exact claim/page component excluded | 48 |
| Primary constraints plus a distinct transitive host component for each chosen claim | 2 |

The original connectivity graph permits a chain of connections through evidence that a given roster need never select. Pairwise resource exclusivity asks which sources and claims the roster actually uses. The certified primary roster uses 98 distinct normalized hosts and 98 distinct pages. Removing any one of 54 essential hosts reduces the optimum from 49 to 48. Removing any of the other 96 candidate hosts leaves 49. These identities are counted under the original normalization. Publisher ownership, shared sourcing and duplicate content can add dependencies that the metadata does not resolve.

The released certificate includes an anonymous witness of 49 choices and a division of all 173 choices into 49 classes whose members each conflict pairwise. At most one choice from each class can enter a valid roster. Independent integer programming and the exact graph solver agreed for all five conditions. The publication contains neither the private incidence map nor any claim, evidence text, URL, or source name. [Count-only result and certificates](../../../results/general_benchmarks_evidence_loss/ld-averitec-source-host-packing.json)

The eight-family metadata gate passed. A separately authorized feasibility audit could freeze eight pairs from the stricter 43-family roster before reading reports. A provenance reviewer would check independent ownership, report version and evidence timing. Two blinded readers could then label the stance and sufficiency of each source separately. The parent audit observed zero cases with both archive captures dated by the claim date. Confirming contemporaneous availability therefore requires separate publication or version evidence. The eight-pair audit would measure whether enough source-separated same-claim stance pairs can be established for a later experiment. It would produce no evidence about model performance or effects of source selection. [Prospective feasibility scope](source-review-plan.json)

```sh
python3.11 -B scripts/replay_inputs/averitec_source_host_packing/verify_public.py
```

The public verifier checks immutable artifact hashes, certificate structure and exhaustive generated fixtures. The private replay calls `packing.py` with the published parent replay and aggregate plus the original authorized training member. With Python 3.11 and SciPy available, compare the resulting aggregate byte for byte. Exact pairwise certificate validity is checked on that replay against the original protected inputs in memory.

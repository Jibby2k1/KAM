# E151 · Canonical Wikipedia identity source qualification

**Decision: stop before sealing article identities or selecting a VitaminC reader roster.** The full public metadata request plan completed. The remaining blocker was the identity of the earlier reservation titles. [Transport receipt](receipts/transport.json) · [Resolution receipt](receipts/resolution.json)

| Metadata evidence | Resolved | Requested |
| --- | ---: | ---: |
| Author revision keys | 7,703 | 7,708 |
| Candidate archive titles | 2,326 | 2,681 |
| Prior reservation titles | 6,388 | 28,977 |

All 790 official Wikimedia requests succeeded on the first attempt, including the 40 screened requests and one final batch for current redirects. The transport took 794.585 seconds within the fixed 1,200-request and 45-minute ceilings. The bound cache verifier validated all 790 recorded response commitments. [Frozen follow-up](FOLLOW_UP.md) · [Execution rules](EXECUTION.md) · [Verified receipt](receipts/verified-receipt.json)

The transport success left 22,589 prior titles without a resolved mainspace page. Independent offline readback distinguished 22,588 official missing-title records and one result outside mainspace. Within those unresolved titles, 94 match a candidate's current title after the original case folding. Seventy-two match a candidate's author archive title after folding. The two folded counts may overlap. The available reservation catalog after the original normalization contained lowercase strings and carried no authenticated historic page or revision keys for these title queries. The stopped decision applies to the two committed reservation inputs and the captured metadata. [Alias readback](receipts/alias-readback.json) · [Sealed inventory counts](receipts/inventory.json)

## Count verification and private replay

The public package includes frozen instructions, original scripts and count-only receipts. Run the standard-library verifier from any directory with Python 3.11.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

The offline replay uses an authorized copy of the original E151 private capture. The directory must contain the exact `inventory.json` and `complete-metadata.json` files. The replay verifies both commitments, re-parses the captured response metadata, and checks the semantic decision. It prints only counts and hashes. The capture contains article identities and stays outside this package. The copied historical acquisition code records the original official request route. Live metadata can change over time. [Original scripts](acquire.py) · [Offline replay](replay_capture.py)

```sh
python3.11 -B "$PACKAGE/replay_capture.py" --capture-dir "$AUTHORIZED_PRIVATE_CAPTURE"
```

Recover the original case-preserving prior source titles or authenticated page or revision keys before attempting another identity assessment. Preserve the stopped E146 and E151 decisions when registering any new source assessment.

Credit VitaminC authors Tal Schuster, Adam Fisch and Regina Barzilay and the Wikipedia contributors. Consult the source's license terms when accessing the original archive. [VitaminC paper](https://aclanthology.org/2021.naacl-main.52/) · [Author data terms](https://github.com/TalSchuster/VitaminC/blob/eb532922b88b199df68ed26afeb58dca5501b52f/DATA_LICENSE) · [Wikimedia API usage](https://www.mediawiki.org/wiki/API:Etiquette)

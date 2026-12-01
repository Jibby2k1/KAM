# E158 · Recovered reservation spelling source gate

**Decision: stop at source qualification.** The official metadata pass resolved 28,473 of 28,977 restored reservation titles. The 504 unresolved results comprised 503 official missing-title records and one page outside mainspace. Article independence stays unverified until those reservation identities close. The frozen E146 and E151 stops remain the decisions for their own rosters. No identity map, reader roster, or benchmark scoring was produced. [Locked protocol](PROTOCOL.md) · [Resolution](receipts/resolution.json) · [Independent detail](receipts/identity-detail.json)

| Official metadata check | Verified | Requested |
| --- | ---: | ---: |
| Restored prior reservation titles | 28,473 | 28,977 |
| Candidate archive titles | 2,326 | 2,681 |
| Author candidate revisions | 7,703 | 7,708 |
| Exact parents on the same article, strictly earlier | 7,701 | 7,708 |
| Current candidate redirects | 4 | 4 |

The local catalog audit restored a publisher spelling for each prior reservation key and regenerated the original FullWiki folded list byte-for-byte. Exact input matching reused 781 unchanged E151 request envelopes. The new pass completed all 718 fresh requests on the first attempt in 724.742 seconds. Independent verification reproduced the prior-title and parent counts and checked all 718 fresh response commitments. Five author revisions were unavailable and two parent timestamps failed strict precedence. None of the 504 unresolved reservation strings matched the candidate archive or current titles under the original folding rule. That string check leaves historical alias membership open. [Local provenance](receipts/local-reservation-provenance.json) · [Transport](receipts/transport.json) · [Independent verification](receipts/verified-run.json)

## Verification and replay

Run the public-safe package verifier with Python 3.11 and the standard library. It verifies the exact historical receipts, locks and aggregate outcome.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

The offline replay uses a separately authorized copy of the original private directory, including `inventory.json`, `exact-cache.json` and `captured-fresh-metadata.json`. It verifies the original byte commitments before independently deriving reservation and same-article parent counts. Original requested titles, article and revision IDs, and official response bodies stay in private input storage. The copied historical acquisition code documents the observed request route. A live metadata lookup would produce a new capture. [Offline replay](replay_counts.py)

```sh
python3.11 -B "$PACKAGE/replay_counts.py" --capture-dir "$AUTHORIZED_PRIVATE_CAPTURE"
```

Credit VitaminC authors Tal Schuster, Adam Fisch and Regina Barzilay and Wikipedia contributors. The authors provide the source archive under the applicable article terms, with CC BY-SA 3.0 as their stated fallback. [Paper](https://aclanthology.org/2021.naacl-main.52/) · [Author data terms](https://github.com/TalSchuster/VitaminC/blob/eb532922b88b199df68ed26afeb58dca5501b52f/DATA_LICENSE) · [MediaWiki API guidance](https://www.mediawiki.org/wiki/API:Etiquette)

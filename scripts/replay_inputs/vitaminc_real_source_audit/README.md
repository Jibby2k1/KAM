# E146 · VitaminC native revision source qualification

**Decision: stop the frozen roster before reader materialization or scoring.** Five selected article titles matched earlier reservations after resolving the authors’ historical revision IDs to current canonical article titles. Four were in test and one was in development. Some public revision and redirect requests also remained unresolved. The study measured source and provenance capacity. The outcome applies to the frozen roster and the two committed prior reservation lists. [Public page audit](receipts/official-page-reservations.json) · [Bounded readback](receipts/official-page-readback.json)

## Frozen sequence and results

1. The source protocol was sealed at 21:37:27 UTC on December 1, 2026, before opening rows. It pinned the official dedicated natural test archive, the companion development and revision-witness sources, the prior reservation inputs, and the 512-test and 64-development component targets. The dedicated real release had 34,481 labeled test rows. The combined release identified 42,290 real development rows through its explicit publisher partition field and excluded 20,764 synthetic rows. [Frozen protocol](PROTOCOL.md) · [Source lock](source-lock.json) · [Aggregate](receipts/capacity.json)
2. Initial full-string comparison qualified 403 test and 229 development dyads after NFC and whitespace normalization. Both preliminary string counts and exploratory exact-token counts were available before the formatting-equivalence amendment was documented. The amendment preceded article-component allocation. It compares complete ordered Unicode word and punctuation tokens and preserves case, word boundaries and every nonwhitespace codepoint after NFC. It leaves the released evidence intact. It identified 8,064 test and 10,075 development dyads that matched both versions of a unique official author witness. The original strict-string rule yielded 83 unreserved components in each phase and missed the 512-test gate. [Documented interpretation](FORMATTER-INTERPRETATION.md) · [Aggregate](receipts/capacity.json)
3. Under exact token equivalence the archived-title audit found 135 reserved components. The test-first partition then left 1,263 test and 1,271 development components. The deterministic candidate roster comprised 512 test cases and 64 development cases. The support evidence occurred earlier or later in 274/238 test cases and 28/36 development cases. An independent readback verified 576 identical author claim pairs, all 1,152 original evidence rows, and both ordered author witness versions for every selected pair. [Aggregate](receipts/capacity.json) · [Independent case readback](receipts/selected-case-readback.json)
4. An initial 12-case public metadata sample resolved all revisions and all strictly earlier same-page parents. The first full page audit resolved 500 of 576 selected revisions and found five additional reservation intersections among the resolved titles. The second readback resolved 300 and found three reservation intersections. It recorded 20 revision HTTP errors and four redirect HTTP errors. No page-ID repeat appeared within or across phases in either resolved subset. Redirect and article independence for the whole roster remained unverified. [Parent spot check](receipts/mediawiki-spotcheck.json) · [Full page audit](receipts/official-page-reservations.json) · [Bounded readback](receipts/official-page-readback.json)

## Replay

The package-only verifier checks every file digest, the original source and protocol commitments, the counts and the stopped decision. It uses Python 3.11 and the standard library. Run it from any working directory.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

For private source replay, use the three author archives and repository data license identified by the immutable URLs in the source lock. Place them outside the package as `vitaminc_real.zip`, `vitaminc.zip`, `vitaminc_flagging.zip` and `DATA_LICENSE`. The checkout argument points to an authorized copy of the two exact reservation inputs at their locked relative paths. The original offline capacity code verifies all archive, protocol and reservation commitments before deriving counts. The independent reader checks the selected claims and preserved evidence against the original archives. The wrapper uses an isolated temporary directory and prints only pass status and receipt commitments. The source archives, reservation contents, article identities, evidence and historic API response bodies remain private. [Locked inputs](source-lock.json)

```sh
python3.11 -B "$PACKAGE/replay_offline.py" \
  --archive-dir "$PRIVATE_ARCHIVES" \
  --reservation-checkout "$AUTHORIZED_RESERVATION_CHECKOUT"
```

The copied public-metadata audit scripts preserve the historical request and retry logic. The aggregate response commitments record the original observations. Live publication, redirects and transport can change, so a new metadata query measures a new capture. The package-only and private archive replay commands operate offline. [First full audit plan](RESERVATION-CHECK.md) · [Bounded readback plan](PAGE-READBACK.md)

Tal Schuster, Adam Fisch and Regina Barzilay released VitaminC with Wikipedia-derived evidence. The authors state that applicable article terms govern the annotations, with CC BY-SA 3.0 as their fallback. Cite the authors and Wikipedia when using the original source material. [Paper](https://aclanthology.org/2021.naacl-main.52/) · [Pinned author repository](https://github.com/TalSchuster/VitaminC/tree/eb532922b88b199df68ed26afeb58dca5501b52f) · [Data terms](https://github.com/TalSchuster/VitaminC/blob/eb532922b88b199df68ed26afeb58dca5501b52f/DATA_LICENSE) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

# Qualify four annual CFR volumes for a natural revision census

The public GovInfo annual edition covers a fixed 2021–2022 commissioning roster of titles 13 and 16. The first HEAD response identifies a valid XML object and contains no Content-Length. A separate first-byte Range request verifies an exact length from the response headers without reading body bytes. The same check qualifies all four original volumes. Their combined length is **19,286,004 bytes**. [Original HEAD stop](metadata-e362/transport.safe.json) · [First Range check](range-e367/transport.safe.json) · [Four-volume metadata](commissioning-e368/transport.safe.json)

Each complete body matches its committed length and publisher last-modified field. Locally sealed SHA-256 receipts retain the contents in owner custody. The published metadata keeps editorial version clocks and file maintenance clocks distinct. [Complete volume custody](body-e369/transport.safe.json) · [Frozen source and matching rules](metadata-e362/PROSPECTIVE_E362.md) · [GovInfo edition guidance](https://www.govinfo.gov/help/cfr)

The commissioning census subsequently verified four exact edition identities and found **3 / 0 matched pairs** across titles 13 and 16. The frozen minimum was six overall and two per title. Replication volumes stayed closed. [Count-only census and replay](census-e370/README.md)

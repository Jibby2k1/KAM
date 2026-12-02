# E216 · O*NET® 30.3 title-source precondition stop

The first conditional request for the public Job Titles text file returned HTTP 412. It rejected the strong ETag supplied by its earlier official HEAD response. The registered protocol stopped before reading any body, with no second file request, alternate path or retry. This represents a failed identity precondition. It does not establish access denial or unavailable publisher records. [Transport receipt](private-source/transport.json) · [Offline stop verification](verified-stop.json)

The intended source qualification fixes the whole O*NET-SOC owner set of every authored long title before filtering. It defines supported exact ownership, wholly visible ambiguity and scoped absence from a predetermined bank. Whole major groups define disjoint phases. The prospective matching uses the same lexical bin within each major, deterministic tie rules and distinct owners. These are prespecified tests. No title-owner or other source-capacity result was measured. [Registered protocol](PROTOCOL_E216.md) · [Official Data Dictionary](https://www.onetcenter.org/dictionary/30.3/text/job_titles.html)

The audit preserves exact conditional transport code and independently checks the zero-byte negative receipt. Generated tests exercise ordered TSV parsing, publisher owner graph structure, rational lexical ties, max matching and exclusion of cross-phase or partly visible owner sets. No publisher data rows, model outputs or HPG were used.

Source attribution is O*NET 30.3 Database, U.S. Department of Labor, Employment and Training Administration. Used under CC BY 4.0. Research protocol and grouping are author modifications. O*NET® is a trademark of USDOL/ETA. [Official license](https://www.onetcenter.org/license_db.html)

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_stop_e216.py | cmp - verified-stop.json
```

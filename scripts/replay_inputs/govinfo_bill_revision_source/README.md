# Historical GovInfo numeric bill revisions

This source qualification selected 12 House bills in each of four Congresses from 113 to 116 using only official archive filenames and declared sizes. Both the introduced and reported editions were required. The final capture admits all **288** expected official files, including text, MODS and PREMIS for **96** editions, with **38,458,847** unique admitted bytes. Every selected text matches the corresponding PREMIS SHA-256. The linked MODS has one day-level publication date for each edition, and every admitted pair has a strictly later reported date. [Frozen plan](PROTOCOL.md) · [Metadata roster commitments](receipts/metadata-receipt.json)

Two independently implemented extractors agree on the leaf-section anchors and text. Keep the first matched section with exactly one explicit USD literal and matching numbered path and heading. The result contains **seven** eligible pairs, with stable counts **0/1/4/2** across the four congresses and **zero** changed values. The structural source gate fails, so the study stops before prompts and model inference. The outcome applies to this fixed version and anchor rule. [Count-only qualification](receipts/aggregate.json)

An offline audit independently binds the issue days and fixity, then verifies the same counts with DOM ancestry and integer-cents scanning. Its count of zero changed leaves also holds before selecting the first eligible leaf per bill. [Independent audit receipt](receipts/independent-count-check.json)

Two capture-format issues were handled without changing the version or source selection. The directory parser now accepts standard printed size syntax and counts unresolved display sizes as outside the size rule. The official MODS files use valid XML without a declaration. The first body capture rejected them. After checking the excluded illustrative edition, only the 96 MODS files were requested again and the original 192 exact text and PREMIS files reused. Capture count and byte total refer to the final unique admitted records. Preserve the publication day separately from ingest time and repository modification time.

## Replay

The original directories and publisher files remain outside the repository. The selection commitment comes before opening the text. On authorized access to those originals, the public replay uses Python 3.11 and system xsltproc on the exact frozen bytes.

~~~sh
python3.11 -B qualify.py --index "$PRIVATE_INDEX" --capture "$PRIVATE_CAPTURE" --out local-aggregate.json
cmp receipts/aggregate.json local-aggregate.json
python3.11 -B verify_counts.py --capture "$PRIVATE_CAPTURE" --public-package . --output independent-check.json
cmp receipts/independent-count-check.json independent-check.json
~~~

The excluded illustrative 116th Congress sample is only used for expected MODS semantics and exact fixity/extractor checks. The metadata and fetch tools can reconstruct an independently timestamped snapshot, with official server changes tracked separately. [GovInfo Congressional Bills](https://www.govinfo.gov/help/bills) · [GPO XML guide](https://www.govinfo.gov/bulkdata/BILLS/resources/BILLS-XML_User-Guide-v2.pdf)

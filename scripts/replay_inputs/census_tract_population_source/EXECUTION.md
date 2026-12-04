# Census source-only execution contract

`zip_metadata.py` requests only the final 22-byte ZIP record and the exact central-directory range it declares. The response must return status 206, exact range and length, the registered Last-Modified and no content encoding before the probe reads any response bytes. Both state probes passed. The separately authenticated publisher field-name workbook is documentation metadata. The archive parser has no network path.

For a future authorized owner acquisition, keep both archives in a protected `0700` or `2700` directory, each an owner `0600` file. Before any ZIP member decoding, seal an owner-only JSON with these exact keys. Fill archive SHA values from the whole acquired bytes and pin the digest of this JSON independently.

```text
study = kam-census-pl2020-owner-acquisition-v1
source_lock_sha256 = 13d53828b7150e4a495fc125e332202c23131c8f2785417296c4659c294cf118
record_members_opened = false
states = {
  Ohio:  {archive_name, archive_bytes, last_modified, archive_sha256},
  Texas: {archive_name, archive_bytes, last_modified, archive_sha256}
}
```

Then use the offline parser on the sealed owner acquisition and a new aggregate path in an owner directory.

```sh
python -B fixture_census_capacity.py
python -B census_capacity.py \
  --archive-dir "$census_archive_directory" \
  --acquisition "$census_owner_receipt" \
  --acquisition-sha256 "$census_owner_receipt_sha256" \
  --output "$census_new_aggregate"
```

The parser validates both full archives before reading either body, then streams only the locked geoheader and segment 01 for each state. The approved expanded bytes total 998,140,824. The process keeps only tract/county identity sets and distinct values per county in memory and issues neither a model role nor a per-family export. Failed structure or custody yields a categorical stop and no aggregate. The safe output reports cohort capacity and data custodial provenance. There are no production role counts yet.

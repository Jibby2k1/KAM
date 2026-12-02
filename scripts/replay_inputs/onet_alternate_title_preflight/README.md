# O*NET® 30.3 occupation alias metadata preflight

The May 2026 archived edition has two exact, versioned tabular files accepted for future bounded review. The Job Titles dictionary documents 57,543 code/title/source records. The Occupation Data dictionary documents 1,016 canonical code/title/description records. The two publisher HEAD responses carry distinct strong ETags and a combined 2,780,387 bytes, below the prospective 5 MiB cap. Only documentation and bodyless responses were read. [Version archive](https://www.onetcenter.org/db_releases.html) · [Job Titles schema](https://www.onetcenter.org/dictionary/30.3/text/job_titles.html) · [Occupation Data schema](https://www.onetcenter.org/dictionary/30.3/text/occupation_data.html) · [Preflight](dedicated-schema-preflight.json)

The proposed benchmark fixes the exact publisher title owner set before splitting. Development and held reserve disjoint SOC major families. Legitimate exact owners absent from a frozen visible bank are scoped absence controls. A whole owner set with several visible owners supplies an ambiguity case. Exact source membership does not imply the same interpretation in an unrestricted natural-language setting. Source-code, matched cue and disjoint-family thresholds remain prospective. [Registered source plan](PROSPECTIVE_ONET.md)

The first redundant archive documentation GET reached the prespecified HTML cap. Its data phase was never entered. The later method checked only the two dedicated publisher schema pages and their linked data-object HEADs. The online archive and license terms have been separately verified. No text data, underlying rows, full ZIP, prompts or model results were opened. [First metadata stop](metadata-preflight.json) · [Dedicated request plan](SCHEMA_ONLY_PREFLIGHT.md)

Source metadata credit goes to the O*NET 30.3 Database, U.S. Department of Labor, Employment and Training Administration. Our phase, grouping, owner and bank rules are researcher modifications. O*NET® is a trademark of USDOL/ETA. The official terms cover earlier archived editions under CC BY 4.0. [Publisher license](https://www.onetcenter.org/license_db.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_metadata_preflight.py | cmp - verified-preflight.json
```

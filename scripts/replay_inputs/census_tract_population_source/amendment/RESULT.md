# Census tract population source qualification

The fixed 2020 Census archives yield **87 Ohio** and **156 Texas** independently grouped county families with three distinct positive, same-digit-width tract populations and a fourth distinct, positive tract population as a same-county foil. Both states exceed their source-only targets. The facts have two agreeing publisher representations, the tract geography record's total population and tabulation P0010001. The census places only a structural upper bound on an experiment. Tokenizer geometry, example construction, unfamiliar-context competence and evidence binding remain unmeasured. [Registered source roles and targets](../PROSPECT.md) · [Aggregate](tract-projected-capacity-54244513.safe.json)

| State | Counties considered | Three eligible populations | Three plus distinct foil | Source target |
| --- | ---: | ---: | ---: | ---: |
| Ohio | 88 | 88 | 87 | 24 |
| Texas | 254 | 183 | 156 | 96 |

The original full-line UTF-8 parser stopped on Texas. The independent field-projection run checked the unchanged archive bytes, field structure, joins and both population values. It found 24 Texas geography records with invalid UTF-8 confined to excluded fields. Every field used analytically decoded strictly as ASCII. The projection counted those rows without replacing any bytes or discarding any record. It traversed 473,454 paired Ohio records and 943,920 paired Texas records. Within the registered tract selectors, 3,168 Ohio and 6,896 Texas tract populations agreed exactly across the two publisher fields, including the zero-value tracts excluded from payloads. [Field projection](AMENDMENT.md)

HPG CPU job **54244513** completed in **45 seconds** with the original acquisition receipt and the frozen field projection. The aggregate digest is **98fe38accbbb875d705fa4f4d2461269131e7a4a659f3d61fd9ac83492821319**. The study issued no model role and released no tract identifiers, individual counts, or model inputs. A future benchmark can pair authentic records with explicitly tagged controlled reassignments. Accuracy on those reassignments would measure whether a model follows the supplied evidence. [Publisher archive guide](https://www2.census.gov/programs-surveys/decennial/2020/data/01-Redistricting_File--PL_94-171/0ReadMe_PL.pdf)

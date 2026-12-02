# E197 · Read the Federal Reserve edition and value before and after release

Untouched Llama reads two natural G.17 archived editions with their published times and two same-unit industry rows. The four choices encode edition and row jointly. Each of the 96 development cases has a cutoff one second before and 60 seconds after release, with two mirrored choice orders per cutoff.

| Development statistic | Untouched Llama | Typed archive oracle | Locked model floor |
| --- | ---: | ---: | ---: |
| Joint exact in all four views | 0/96 | 96/96 | 60% |
| Pooled joint exact for each cutoff | 88/192 (45.83%) | 192/192 | 70% |
| Pooled edition accuracy | 95/192 (49.48%) | 192/192 | 75% |
| Pooled numeric accuracy | 133/192 (69.27%) | 192/192 | 75% |

Each cutoff-blind baseline gets **96/192** pooled joint and **144/192** values. In the unchanged mature stratum, Llama gets **88/96** values and **48/96** editions. Identical numbers can remain correct while the selected edition is wrong. The GPU prediction job **53745093** completes in **1:14** and seals its predictions. CPU job **53745424** writes the authenticated aggregate then exits **2**, the registered development stop. Held role bytes remain unrendered by the reader. [Sealed competence decision](receipts/decision.json) · [Scheduler](receipts/slurm-accounting.txt)

The panel measures closed-choice reading when two authenticated editions and their declared publication clock are supplied. It does not measure open numeric transcription, public web arrival, or architecture performance. The exact typed lookup needed neither model fitting nor format tuning. [Original publisher source and exact typed check](../fed_g17_edition_lookup/README.md)

Run `python3 -B verify_public.py` for public scope and arithmetic, or use the authorized private-stage procedures in the [protocol and custody handoff](source/STAGE_HANDOFF.md) to reproduce predictions and grading.

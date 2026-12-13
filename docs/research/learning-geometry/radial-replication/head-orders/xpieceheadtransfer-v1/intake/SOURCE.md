# Transfer to European research project objectives

We used the [European Commission CORDIS Horizon 2020 catalogue](https://data.europa.eu/data/datasets/cordish2020projects?locale=en), specifically its [projects and organizations export](https://cordis.europa.eu/data/cordis-h2020projects-csv.zip). The archived catalogue labels this distribution COM_REUSE under the [European Commission reuse notice](https://cordis.europa.eu/about/legal/en). We used the project objective, removed markup, decoded entities, normalized whitespace and tokenized the resulting text. We excluded explicit rights notices and report only aggregate information. The catalogue label cannot establish the status of every third-party contribution.

## Selection

The fixed sample contains 1,024 funded projects with start dates in 2014–2023. We examined 23,765 of 35,389 projects in deterministic hash order. We required unique project IDs, coordinator IDs, normalized coordinator names, titles and objective digests. We excluded the corresponding families of 1,792 earlier reports and 1,024 earlier project objectives. The text screen favors long, predominantly English objectives. A project had to pass lexical overlap and exact token checks. We retained one central window per project with 151 tokens and 150 next-token targets, for 153,600 targets in total.

A second pass reproduced the windows. Their 122,880 contiguous 32-token sequences were all distinct. None occurred among 30,025,079 reference sequences checked across the training and development streams, earlier evaluation panels including PNNL, and additional CORDIS and journal records. These checks cannot exclude shorter common phrases or paraphrases.

## Dependence and scope

Each exchange pairs two projects from the same master funding call. The 512 fixed pairs span 166 calls, with 2 to 20 works per call. Funding calls should remain intact during resampling. The organizational audit includes consortium members in addition to coordinators. Of 6,419 recorded organization IDs, 1,231 occur in multiple selected calls. Such overlaps affect 754 works. Fifty pairs share a member within the pair. In total, 798 works share some organization with the earlier CORDIS projects. These counts use the full membership records regardless of participation dates. Calls may therefore remain dependent.

These are new works for the attention-head test, drawn from a different source and genre than the PNNL reports. CORDIS contributed to other KAM studies. The test cannot by itself separate genre from institutional differences, establish independence of all contributors, or support a chronological forecasting claim.

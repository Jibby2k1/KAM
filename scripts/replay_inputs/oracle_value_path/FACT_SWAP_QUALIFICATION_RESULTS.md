# Source-only fact-swap qualification

Both exact 2Wiki source qualifications stopped before releasing model input or answer keys. The required counts were 32 fit, 12 development, and 48 held groups, with at least two template families per role. The second stage added literal relation patterns and retained every named prior reservation. Both stages used the same pinned publisher-train source and kept the changed fact at the same encoded width.

| Source stage | CPU job | Fit | Development | Held | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| v1 | 54022317 | 1 | 2 | 13 | Source shortfall |
| v2 | 54022968 | 14 | 2 | 0 | Source shortfall |

V2 uses a new deterministic role hash. Its per-role counts belong to that source version. The first v1 launch stopped at an inherited setgid mode bit before running Python. Clearing the bit allowed the unchanged stage to complete as job 54022317.

| Count | v1 | v2 |
| --- | ---: | ---: |
| Publisher rows scanned | 167,454 | 167,454 |
| Prior questions | 320 | 320 |
| Reserved template-family rows | 279 | 279 |
| Witnessed candidate chains before document pruning | 1,787 | 1,800 |
| Prior-document rejections during pair selection | 1,504 | 1,508 |
| Attempted partners rejected by literal, width, or sham checks | 102 | 64 |

The v2 audit used the original family-to-role hash to count unreserved v1 chains before finding new partners. The role counts below measure possible candidate chains. A two-chain family can still lack a valid matched pair.

| V1 role | Literal template families | Reserved oracle families | Zero remaining | One remaining | At least two remaining | Unreserved chains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 109 | 1 | 96 | 10 | 2 | 15 |
| Development | 48 | 0 | 45 | 2 | 1 | 8 |
| Held | 84 | 0 | 71 | 9 | 4 | 54 |
| All | 241 | 1 | 212 | 21 | 7 | 77 |

The v1 grammar leaves 77 chains before pairing. Reaching the three role sizes would require 184 distinct chains even with perfect matching. V2 added 13 witnessed candidates before document exclusions and still missed capacity. These are source stops for the specified grammars and overlap rules. No model was scored. [V1 scope](FACT_SWAP_SOURCE.md) · [V2 scope](FACT_SWAP_SOURCE_V2.md)

The publisher-train FinQA ledger already accounts for its 6,251 rows. Earlier fitting or tuning used 3,470, the dev-connected source graph excluded 2,768, and the malformed-support quarantine excluded 13. The 85-question and 31-component figure refers to a stricter publisher-test sensitivity, after reserving all train reports. The separate E434 test cohort was already assessed. [Train ledger and prior fit](../finqa_retrieval_source/README.md) · [Official-test exposure audit](../finqa_held_source/README.md) · [Prior operand assessment](../finqa_operand_forced_reader/README.md)

## Reproduction

Both stage roots are mode 700 and remain separate. The v2 public-code stage manifest SHA-256 is `afa9115bf14c3e2fb16bc3a00c1afadc646afaba8137dcddb3aa8511d50b91e4`. The v1 stage manifest SHA-256 is `e64c7804bb934e45ff797061c5c41d134668a0404146194f608ebf14a46ce678`. An unchanged rerun needs a new owner-only output directory, since the driver writes a fresh `qualified/` directory.

```sh
cd "$stage"
sha256sum --quiet -c FACT_SWAP_V2_STAGE.sha256
sbatch --parsable --partition=hpg-default --account=uf-dsi --qos=uf-dsi \
  --job-name=kam_fact_swap_source_v2 --cpus-per-task=1 --mem=8G --time=00:18:00 \
  --output="$stage/%j.qualify.out" --error="$stage/%j.qualify.err" \
  oracle_value_path/qualify_fact_swaps_v2.sbatch "$stage"
```

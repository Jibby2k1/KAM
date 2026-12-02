# WinoGrande source qualification

The official AI2 WinoGrande 1.1 archive matched its precommitted 3,395,492-byte length and SHA-256. The archive inventory includes the leaderboard and score sidecar entries by name and size. The qualification decompressed only the 10,234-row train-L and 1,267-row development JSONL members. Inline answers were checked for the declared 1/2 schema and discarded before selection, grouping, and assignment. The original sidecars are reserved for sealed scorer runs.

| Scope | Rows | Registered components |
| --- | ---: | ---: |
| Selected calibration | 192 | 192 |
| Complete official development | 1,267 | 821 |

The parent source graph had 3,306 components. The 473 mixed split components excluded 2,852 train rows from calibration. The 2,485 train-only components supplied the selected calibration roster. The fixed forward/mirror assignment was 96/96 in calibration and 633/634 in held, balanced within each visible-length bucket. Its hash reads no labels. The separate one-token audit found 362 pairs within the full train-L pool, 19 within dev, and zero cross-pool pairs. A separate replay verified exact component membership, local role joins and the near-replacement audit. Cluster counts refer to the registered exact grouping rules and support conditional bootstrap accounting.

This is a source-stage result. It includes neither model scores nor token inputs. The prospective plan's original citation points to a different paper. The correct source is [Sakaguchi et al., WinoGrande, AAAI 2020](https://ojs.aaai.org/index.php/AAAI/article/view/6399).

## Verification

Verify the aggregate package with `shasum -a 256 -c SHA256SUMS`. Python 3.11 with its standard library suffices for the generated and source-only replays. Use an already locally authenticated archive. These commands place both private replay roles in a local owner-only scratch path.

```sh
scratch=$(mktemp -d)
python3 -B fixture_source_e224.py --output "$scratch/generate.json"
cmp "$scratch/generate.json" generated-source-fixture.json
python3 -B qualify_e224.py --archive "$PINNED_OFFICIAL_ARCHIVE" \
  --transport transport.json --output "$scratch/protected-replay"
cmp "$scratch/protected-replay/qualification.json" qualification.json
python3 -B verify_e224.py --archive "$PINNED_OFFICIAL_ARCHIVE" \
  --qualification "$scratch/protected-replay" \
  --qualification-sha 3b200a7b37c89d5976ea7dece6e5e9245719ea059d034fcf53d470ec826321bb \
  --output "$scratch/result.json"
cmp "$scratch/result.json" independent-source-verification.json
```

# Frozen record-address stress test

Changing only the printed reference exposed a shortcut in the full-view both-SiLU head. Across all five frozen seeds, it scored **192/192** before the valid key changed. After the question addressed a different record with the same two names and reversed roles, it flipped zero predictions and scored **0/192**. Restricting the **same checkpoint** to the uniquely addressed record restored **192/192**, with every prediction flipping as required.

| Condition | Full score | Full with printed-key validity guard | Full checkpoint restricted to the printed-key record |
| --- | ---: | ---: | ---: |
| Original valid reference | 100% strict | 100% strict | 100% strict |
| Valid reference changed | 0% strict | 0% strict | 100% strict |
| 16 or 32 reversed-role fillers, each voice mix | 100% strict | 100% strict | 100% strict |
| 960 invalid references | 0% correct abstention | 100% correct abstention | 100% correct abstention |

Strict completion requires every voice, role query, and mirrored candidate order for a base unit. The raw permissive stress score answered every invalid row with a nominal binary margin of at least `log(9)`. All those wrong answers preserved exact A/B score antisymmetry. The original fit's strict input layer would reject duplicate or absent addresses. The permissive numbers deliberately expose the score from those unsupported inputs. The guard uses only exact printed-key uniqueness and lexical membership of the two choices in its record. It matches the 960 invalid labels in this exact scaffold. A structurally valid reference can still lead the full score to the wrong answer, as the valid swap demonstrates.

Atomic signed margins explain the result. At exact matching records, both-SiLU margins in favor of the record's own grammatical answer range from **+13.381 to +28.651**. At nonmatching records they range from **−38.463 to −11.577**. An opposite-role filler inverts that negative vote into support for the original target. These atomic votes reconstruct the pooled logits within `3.82e-6`. The nominal margin is uncalibrated. Nonmatching header spellings that differ by one character leave logits identical to far spellings because the feature map uses exact equality. Moving the original target between first, middle and last changes raw logits by at most `3.82e-6` and changes no decisions. Those numerical invariances follow the features and their mean pooling.

The source has 4,224 presentations from 24 fresh seeded units under the already held-out generated vocabulary. It crosses 22 constructed record and address interventions. All 40 original fit checkpoint digests were checked and no refit occurred. The length-only feature extension exactly matched per-record features on all 1,536 original transfer presentations. The blind score file was sealed before opening the separate stress labels. The independently checked exact product of the three supplied orientation cues gave every generated valid answer and abstained on every invalid input under the same key guard. These results diagnose this generated pointer-feature task and do not estimate natural-text retrieval or semantic grounding.

## Replay

Use Python 3.11 with NumPy 2.4.6 and PyTorch 2.10.0, plus the pinned upstream generated grammar, original reader fixture and original pilot checkpoints. The exact saved checkpoint bytes are a replay dependency. A fresh refit would be a separate run. The local data and checkpoint roots are supplied through `GRAMMAR`, `ORIGINAL`, `PILOT`, and `FROZEN_FIT`.

```sh
python -B score.py --self-test
python -B evaluate_stress.py --self-test
python -B build_stress.py --grammar "$GRAMMAR" --output local-stress
python -B qualify.py --grammar "$GRAMMAR" --source local-stress --out local-qualification.json
cmp qualification.json local-qualification.json
python -B score.py --stress local-stress --original "$ORIGINAL" --pilot "$PILOT" \
  --fit "$FROZEN_FIT" --qualification local-qualification.json \
  --qualification-sha256 9f30a618adacbf2f01944000d72da9eed365843a09e6198dff213d15684f588f \
  --preregistration preregistration.json --out local-blind
python -B evaluate_stress.py --source local-stress --stage local-blind \
  --sealed 7b0093805e97802feadb055cf2838c4172b55c17edc7d1409199a9a061a0c993 \
  --preregistration preregistration.json --out local-aggregate.json
cmp aggregate.json local-aggregate.json
```

Aggregate SHA-256 `703ac3f6fcf29b79341ba4b30c045527817f1b9c520150ac7056a3aa21d556c0`.

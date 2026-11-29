# Does evidence supervision improve use of the earlier bridge?

Endpoint supervision improved the fixed 8K HotpotQA evidence choice. This intervention tests whether the improvement required earlier evidence in the prompt. Select 48 hash-ranked eligible questions on each of the first HotpotQA and MuSiQue panels, 24 with linked distractors and 24 without. At both prompt widths, replace the earlier bridge span or an equally long background span with the same donor tokens. Keep block zero, the two answer candidates, their positions, and the complete context length unchanged. Require that the replaced prefix contain no remaining literal bridge anchor and that the donor contain no bridge anchor or recorded answer. Use the same three protected-trained seed pairs and score both inference policies. [Matched endpoint supervision study](EVIDENCE_LOSS.md)

## Earlier-passage intervention

The added endpoint loss retained a **36.81-point advantage** on 8K HotpotQA with the earlier bridge removed under protected inference. The newly supervised model reached 79.17% and its matched control reached 42.36%. At 8K on MuSiQue, the corresponding accuracy after removal was 52.78% versus 49.31%. The paired interaction for protected MuSiQue at 8K was −0.69 points [−8.33, +6.94]. These results indicate that the HotpotQA recovery can be achieved largely through cues that survive the early edit, whereas a reliable increase in long-distance use under protected attention remains to be established.

Define earlier sensitivity as the score under the background edit minus the score under the earlier edit. The last two columns report how much endpoint supervision changes that sensitivity, after subtracting the matched zero-loss control. Signed margin is the gold-signed difference between the two order scores.

| Panel | Width | Inference | Evidence loss gain with bridge removed | Sensitivity change, mirrored pp [95% CI] | Sensitivity change, logits [95% CI] |
| --- | ---: | --- | ---: | ---: | ---: |
| HotpotQA | 4K | Flash | +52.08 pp | −27.78 [−40.28, −15.97] | +0.238 [−0.243, +0.733] |
| HotpotQA | 4K | Protected | +39.58 pp | +10.42 [+0.69, +20.83] | +0.444 [+0.123, +0.774] |
| HotpotQA | 8K | Flash | +49.31 pp | −4.17 [−13.19, +4.17] | +0.303 [+0.165, +0.435] |
| HotpotQA | 8K | Protected | +36.81 pp | +7.64 [−1.39, +16.67] | +0.043 [−0.151, +0.235] |
| MuSiQue | 4K | Flash | +12.50 pp | −1.39 [−11.11, +8.33] | +0.617 [+0.260, +1.007] |
| MuSiQue | 4K | Protected | +25.69 pp | −0.69 [−9.72, +7.66] | +0.214 [−0.042, +0.479] |
| MuSiQue | 8K | Flash | +6.25 pp | +2.08 [−3.47, +8.33] | +0.154 [+0.075, +0.238] |
| MuSiQue | 8K | Protected | +3.47 pp | −0.69 [−8.33, +6.94] | +0.095 [−0.050, +0.244] |

Under Flash, the earlier edit reduced signed margin more after supervision on MuSiQue at both widths. Under protected attention the MuSiQue margin and accuracy interaction intervals all span zero. The clearest protected evidence-use signal appears on the smaller 4K HotpotQA panel. The intervention edits a particular earlier span and isolates its relevance relative to the matched replacement. It leaves other text and learned background knowledge available, and the 48-question results condition on eligibility for this edit.

## Can the 4K margin certify the 8K choice?

Lean gives an exact sufficient condition for the choice to survive if the two individual score shifts have known bounds. For each corpus and model condition, calibrate a common single-order drift envelope on half the question families using their maximum across seeds and orders. Apply the empirical 95% envelope to the other families and require the absolute 4K mirrored margin to exceed twice that envelope. This was a diagnostic of whether the bound is tight enough to use. It accepted **0 of 3,048 seed-question decisions** across the audited cells. Observed held-out drift coverage ranged from 85.71% to 100%, and 950 mirrored decisions changed sign. The proof remains conditional on justified drift bounds. The global empirical envelope was too loose to certify decisions on these panels. [Transfer theorem](EvidenceLoss.lean) · [Drift replay](../../results/general_benchmarks_evidence_loss/length-drift.json)

HPG CPU job 53233820 froze the intervention. GPU jobs 53251994, 53255695 and 53255696 scored the six checkpoints on RTX PRO 6000 across Bala, UF-DSI and UF-SPS. Intervals resample families conditional on the three seeds. [Paired summary](../../results/general_benchmarks_evidence_loss/intervention-summary.json) · [Six original evaluation receipts](../../results/general_benchmarks_evidence_loss/intervention-outcomes.json.gz) · [MuSiQue edit manifest](../../results/general_benchmarks_evidence_loss/intervention-musique-manifest.json) · [HotpotQA edit manifest](../../results/general_benchmarks_evidence_loss/intervention-hotpot-manifest.json)

## One-sided margin erosion

A second replay uses the same hashed family split and calibrates the one-sided change in the 4K winner's signed mirrored margin at 8K. It takes the maximum over all questions and seeds within each calibration family, uses the same nominal 95% rank, and accepts a 4K decision only when its strictly positive margin exceeds the bound. Count 8K ties as decision changes. The comparison audited 3,048 seed-question decisions and accepted 100 (3.28%). Eight accepted choices changed, all outside their estimated erosion bounds. Observed coverage across family-by-condition cells was 502/512 on HotpotQA and 475/504 on MuSiQue. The accepted subset had 8% change risk in this replay. Uniform rank coverage applies marginally to exchangeable families, and acceptance can concentrate the errors. [Lean rank and erosion proofs](CalibrationRank.lean) · [One-sided replay](../../results/general_benchmarks_evidence_loss/signed-length-drift.json) · [Frozen input manifests](../../results/general_benchmarks_evidence_loss/signed-length-drift-input-manifests.json.gz) · [Original outcomes](../../results/general_benchmarks_evidence_loss/outcomes.json.gz)

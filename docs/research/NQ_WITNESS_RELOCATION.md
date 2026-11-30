# Can a narrow Flash window use nearby natural evidence?

On the matched Natural Questions witness-removal test, full Flash improved the paired-only score's removed-versus-sham direction by 15.28 points over the 32-query window. Test whether moving the intact witness near the question also recovers open-answer quality under a narrow window in new full articles. [Witness-removal result](NQ_FULL_CONTEXT_ANSWERABILITY.md#paired-removal-of-annotated-witnesses)

Freeze 48 supported articles with one contiguous union of annotated long-answer witnesses. Reserve all 336 articles from the completed Natural Questions calibration and test, along with the known reader adaptation and SQuAD transfer exclusions. Verify every accepted normalized short-answer string occurs inside the moved witness and remains in both layouts. Use 24 articles at 2K–4K and 24 at 4K–8K. Swap the exact witness block and the remaining article body. Leave the title, question, chat instruction and every token intact. The median witness has 127.5 tokens and moves 3,868.5 tokens between layouts. The test changes document layout deliberately. [Input commitments](../../results/general_benchmarks_evidence_loss/nq-witness-relocation-manifest.json) · [Exact token permutation proof](TokenRelocation.lean) · [Fixture builder](../../scripts/prepare_kam_nq_witness_relocation.py)

On HiPerGator RTX PRO 6000 GPUs, use the same three frozen checkpoints and a 24-token greedy budget. Compare 32-query, 256-query, and full Flash on paired normalized text F1 and EM, false abstention, first decision and complete generation. The 12 shards use B4 length buckets and rotate reader and layout order. Bootstrap articles with all three checkpoints kept together. The primary contrast subtracts the full-Flash last-minus-first F1 change from the 32-query last-minus-first F1 change. Require at least five points and a paired 95% lower bound above zero to support a relocation-specific recovery in the narrow reader. Report the 256-minus-32 first-position contrast to quantify the alternative of a wider window. [GPU runner and analysis](../../scripts/eval_kam_nq_witness_relocation.py)

## HiPerGator answer results

Moving the intact witness to the end changed F1 by **−3.50 points [−9.93, 2.13]** for 32-query Flash and **−3.23 [−7.73, 1.34]** for full Flash. Their prespecified interaction was **−0.27 points [−7.88, 7.00]**. The 256-query window's F1 advantage over 32 queries with the witness first was **3.39 points [−1.30, 9.22]**. The primary recovery criterion was unmet. The exact permutation retains evidence and changes the surrounding article order, which can also affect natural answer quality. [Full paired results and latency](../../results/general_benchmarks_evidence_loss/nq-witness-relocation-summary.json) · [Twelve GPU receipts](../../results/general_benchmarks_evidence_loss/nq-witness-relocation-outcomes.json.gz)

| Reader | Witness first F1 / EM | Witness last F1 / EM | First-token p50, first / last |
| --- | ---: | ---: | ---: |
| 32-query Flash | 67.26 / 51.39 | 63.75 / 49.31 | 905 / 910 ms |
| 256-query Flash | 70.64 / 55.56 | 67.93 / 54.86 | 911 / 915 ms |
| Full Flash | 73.37 / 59.72 | 70.14 / 56.94 | 951 / 951 ms |

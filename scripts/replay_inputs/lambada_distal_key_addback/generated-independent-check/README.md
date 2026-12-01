# E177 independent generated grader and key-mask audit

Run with Python 3.11, NumPy and CPU PyTorch. The audit authenticates the exact E177 runner sources before importing the grader and native geometry. It reads no experiment outcomes, private source rows, or role files.

```bash
python3.11 -B grader_audit.py --stage "$PINNED_E177_SOURCE_DIR" --output "$NEW_RECEIPT"
cmp generated-grade-audit.json "$NEW_RECEIPT"
```

The scalar reference accumulates all five contrasts, the three per-word or per-token denominators, and the quantile endpoints independently of the vectorized implementation. It resamples the same generated seeds and source groups jointly across views. Six fixtures cover crossed seed and cluster variation, above-one and negative ratios, entirely nonpositive denominators, and a positive point denominator with 309 of 8,192 nonpositive bootstrap draws. The last case closes ratio inference. Its descriptive point fraction is 4/3. The heterogeneous case distinguishes the ratio of paired means (0.4444) from the mean of ratios (0.6305).

The geometry fixture checks every recorded backbone mask bit and the matching adapter key filter through the actual decoder dispatch. It checks 49,152 mask bits, 24 scored position/key sets and 22 expected add-back key edges relative to local. Four modes share original IDs, position phases and teacher-forced labels. The fixture checks dispatch and exact structural support. Native model inference is covered by the separate E177 runtime canary.

The archived primary output has the registered ratio uncertainty and invalid-denominator semantics. Its reported contrasts contain the absolute sham gain and the signed full-minus-target gap. A separately normalized sham fraction was requested in the frozen protocol and requires an explicit paired summary. The generated receipt includes its independent reference values.

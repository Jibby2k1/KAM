# E380 · Owner-local paired metrics

The pure NumPy function is `metrics_e380.grade(scores, labels, groups)`. It accepts an ordinary floating array shaped `(7, 3, n, 2)`, the original boolean answers and aligned integer component IDs. The caller authenticates custody, orders every mode and score row, and requires the native `n=3270` before grading. The function accepts smaller generated fixtures. `MODELS` specifies the exact E361 reader slot keys and `MODES` lists full, title-only and question-only. The two last-axis entries are the Yes and No token logits. BoolQ author True means Yes. An exact tie selects No.

The output is JSON-compatible aggregate data. Use `models[key]["modes"][mode]` for accuracy, correct and confusion counts, balanced accuracy, per-class F1, MCC, tie-aware AUROC, binary NLL in nats, Brier score, mean signed margin and exact tie count. AUROC ranks the Yes minus No logit difference with half credit for tied positive-negative pairs. Binary NLL is the two-token logsumexp minus the author-token logit. Brier averages squared error in the probability of Yes. With one observed author class, balanced accuracy and AUROC are null. F1 with empty denominator and MCC with zero denominator are zero.

Use `accuracy_contrasts` for all three KAM–dot accuracy differences and both full-versus-visibility interactions. Every effect has a fixed equal-seed point, paired central 95% component-bootstrap interval, seedwise points and intervals, and exact paired denominators. The paired bootstrap uses PCG64 seed 380129 and 8,192 samples over sorted component IDs. All arms, contrasts and fixed seeds share the draws, and each draw uses its own actual row count. The sealed decisions require an exact integer comparison at +2 percentage points, a positive interval lower bound and strictly positive effects in all three fixed seed pairs. Full minus question-only is descriptive. The caller adds separately authenticated hardware timing and custody receipts. The return value contains only aggregate counts and estimates. Generated replay reads no native source.

Use Python 3.10 or later and NumPy 1.22 or later for the generated-only regression test.

    shasum -a 256 -c E380_METRICS.sha256
    python3.11 -B fixture_metrics_e380.py --output "$NEW_RECEIPT"
    cmp "$NEW_RECEIPT" E380_METRICS_GENERATED.safe.json

The fixture compares metrics against a rational and direct-pair oracle, reconstructs all 8,192 resamples from unequal groups using explicit row expansion, checks exact practical/interval/seed decision edges and executes a synthetic 3,270-row overall workload.

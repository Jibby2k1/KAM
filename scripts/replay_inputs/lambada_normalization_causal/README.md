# Remove the crossed interaction before and after Llama RMSNorm

This fixed-cohort intervention reuses **256** LAMBADA passages, producing **283** teacher-forced target-token steps, and one untouched Llama 3 8B Instruct checkpoint. Compare symmetric removal of the true crossed content-position contrast with an orthogonal rotation of the same contrast. Apply each edit before RMSNorm with the original gain frozen, before RMSNorm with the stock gain recomputed, or after RMSNorm. The readout head and target rows stay fixed.

| True-center joint view | Projected NLL | Rotated NLL | Paired NLL increase [95%] | Projected / rotated exact word |
| --- | ---: | ---: | ---: | ---: |
| Pre-normalization, recomputed gain | 1.85857 | 1.64780 | 0.21077 [0.14933, 0.27440] | 61.72% / 65.63% |
| Pre-normalization, frozen gain | 1.87414 | 1.64439 | 0.22975 [0.16825, 0.29341] | 61.72% / 66.02% |
| Post-normalization | 1.87815 | 1.64321 | 0.23493 [0.17093, 0.30090] | 60.94% / 65.63% |

NLL is nats per answer word. The untouched no-op is **1.63346 nats** and **65.63%** exact. The registered post-normalization primary passes the **+0.10** practical loss threshold and has a positive lower paired bound. Its sham-center effect is **−0.01972 [−0.05136, +0.01266]**. In the true-center view the post intervention changes factorial word-loss interaction by **−1.74477 [−2.06837, −1.42642]** nats. Thus the crossed contrast remains consequential after normalization and when recomputation is blocked. The pre-normalization paired effect is **0.01898 nats smaller** with recomputation than with frozen gain, with paired interval **[−0.02589, −0.01230]** for recomputed minus frozen. That contrast compares the realized intervention paths.

The pooled post-normalization projected-versus-rotated movement mismatch is at most **0.00921%**. Before normalization, measured downstream head-input mismatch is at most **4.28%** with frozen gain and **5.90%** with recomputation. Both meet the paired **10%** pooled allowance. One of 33 individual batches per blind center missed that allowance for recomputation. The registered inference conditions on this previously studied 256-passage cohort, one model, and the chosen rotation. It leaves independent corpus confirmation and other normalization implementations open.

GPU job **53761460** completed on Joel RTX in **4:05**, without roles. The CPU custody job **53762308** completed in **0:25** after verifying **2,560** prior no-op rows against each historical reference and **4,096** earlier late-arm rows exactly. Only afterward did the scorer open the roles and compute 8,192 paired passage draws. [Registered protocol](source/PROTOCOL_E241.md) · [Generated fidelity](../lambada_final_norm_generated/README.md) · [Exact gain decomposition](../rms_gain_factorial_lean/README.md)

Run `shasum -a 256 -c SHA256SUMS` and `python3.11 -B verify_aggregate.py` to verify sealed public counts, metrics, numerical scope and decision. The original score arrays and role assignments remain in HPG custody.

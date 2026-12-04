# The Natural Questions gold-logit bend appears before final normalization

On the same 16 Natural Questions engineering articles and three fixed checkpoint fits, the original gold-answer logit response fell from **1.60640** at edit size \(1/256\) to **0.46736** at the full edit. Both quantities are signed responses per target token and unit edit size, for a full answer-informed witness write minus its in-span counterpart. The four-dose repeat recovers every corresponding gold-logit aggregate of the original secant study. [Original secants](../secants/RESULT.md) · [Frozen protocol](PROSPECT.md) · [Exact aggregate](rms-aggregate-54263134.safe.json)

| Change from smallest to full edit | Mean | Simultaneous paired 95% interval |
| --- | ---: | ---: |
| Observed correct-answer logit response | −1.13905 | [−1.70681, −0.57128] |
| Pre-normalization residual read at the stock RMS scale | −1.16343 | [−1.73119, −0.59566] |
| Contribution of the changing final RMS scale | +0.02440 | [−0.54336, +0.59216] |

The pre-normalization term fell in all three fixed fits and both context-width bands. The final scale change slightly offset the bend at the point estimate. Its interval leaves substantial uncertainty about the contribution. Exact numerical corrections for the terminal normalization and vocabulary head contribute **+0.00000893** and **−0.00002767** to the pooled bend respectively. The decomposition applies to the two represented terminal residuals and their original readout. Causal attribution to the live normalizer or a particular earlier layer requires a separate intervention. [Checked mathematical identities and scope](formal/VERIFICATION.md)

The editorial control's descriptive gold-logit bend was **−0.05227**. The witness-minus-editorial difference was **−1.08678**. The natural comparison direction had a bend of **+0.000139** on the witness bank. The data and answer-informed direction reuse the development role. Confirmation stayed sealed. [Figure and course explanation](https://www.raulv.dev/KAM/results.html#nq-final-rms-bend)

The original signed edit endpoints and archived gold, log-partition and likelihood means were reproduced. HiPerGator non-Bala GPU jobs **54259613**, **54259595** and **54259596** completed in **16m08s–16m16s**. Independent CPU grade **54263134** completed in **6s**, with SHA-256 **0173cbf2d970f62ec32d1e4fbc191a837edbdd6a34304fdecd50b81072242cc7**. It used paired whole-article bootstraps stratified by width and preserved all fixed-fit and dose counterparts. Model tensors, trial rows and tapes remain in their original owner-only storage. [Execution and authentication](EXECUTION.md) · [Exact figure replay](plot_final_rms.py)

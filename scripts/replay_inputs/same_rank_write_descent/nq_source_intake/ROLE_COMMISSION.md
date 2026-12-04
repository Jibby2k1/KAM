# Compile the matched loss and paired-basis path on generated inputs

This technical run uses one exact archived Llama route, top-four odd at block 16, and generated vocabulary IDs. The 16 invented basis families exercise all three objective views. The two artificial groups use 128 and 256 prompt tokens to keep solver commissioning small. A separate width-8,192 sequence, including two answer-prefix tokens, exercises the multitoken backward path. An independently generated group tests the four basis-specific coefficient updates using one fixed optimizer and teacher. This run has no score target or real-source role.

Authenticate the completed original native commissioning stage. At zero coefficients, require bitwise stock agreement on a three-token full-vocabulary readout. Change the later offered answer-prefix token and require unchanged earlier logits. Compute both paired and shuffled cross moments and the marginal covariance in FP64, with exactly the same I, S and R loss weights. Stop with aggregate geometry if one of the fixed basis spectra cannot be admitted.

The generated coefficient step consumes all three unweighted per-view objectives with one-half weight each, then performs one scalar 0.03125 SGD step with Frobenius gradient cap 1. Verify the frozen reader and route operands, represented BF16 up-matrix changes, and changes to the native output logits. These artificial settings commission the mechanism. A natural input uses its own separately frozen learning protocol and source roles.

    sbatch [one non-Bala RTX PRO 6000, four CPUs] commission_roles.sbatch COMMISSION_SHA

The manifest binds the new generated fixtures, objective and streaming basis implementation. The native stage's own exact deployment remains unchanged. Emit only generated aggregate statistics and scheduler identity. [Earlier native 8K check](../native_commission/COMMISSIONING_RESULT.md)

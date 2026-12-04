# A write space can contain useful directions that the model cannot learn from its current reads

Optimizing a coefficient matrix in a fixed orthonormal write basis projects the ambient update onto that span. The projected gradient depends on which frozen feature occurs with each reader gradient. A large marginal gradient norm can miss this pairing entirely. In the checked example, the axis with eight times as much centered witness variance has zero shared-update gradient. The other axis has nonzero gradient because its features and loss directions reinforce each other. [Seventeen checked statements and the worked example](formal/VERIFICATION.md)

The CPU prototype keeps one up matrix of fixed width, builds candidate write bases from designated training-role features, and changes only a small coefficient matrix. It includes a frozen in-span comparator and an independent random complement. The generated fixture checks exact initialization at the original BF16 words, the rank bound, analytic gradients, and invariance of scalar descent under a change of coordinates within the same span. The basis constructed by witness covariance is a hypothesis. The proof shows why a paired feature-and-gradient measurement is needed to evaluate it. No real source, checkpoint fit or held inference enters this prototype.

Use a Python environment with PyTorch and Transformers. From the repository root, put the existing public adapters on Python's search path and run the generated checks.

    PYTHONPATH=scripts:. python -BWerror scripts/replay_inputs/same_rank_write_descent/fixture_same_rank_core.py --public-adapter

The deployed BF16 computation, ordinary reader behavior and cross-family training effect require independently registered tests. [Current matched frozen-reader directions](../nq_value_direction/PROSPECT.md)

The first-order decrease on another family equals the training step size times the inner product of the two projected gradients. A separate checked bound describes how much the projected gradient can shift before local transfer ceases to be guaranteed. The generated study also decomposes the measured change in held error into alignment with the stock residual and the energy of the learned correction. [Transfer proof and exact decomposition](transfer/VERIFICATION.md)

The native path passed generated checks through 8,192 tokens for soft odd, top-four odd and top-four SiLU routing. Every route reproduced the original BF16 logits at zero coefficients and passed the isolated-update checks. The next design compares basis selection from the full feature–gradient pairing, its marginal gradients and a within-prompt shuffled control, while holding the rank, optimizer observations and query weights fixed. [Native commissioning and receipts](native_commission/COMMISSIONING_RESULT.md) · [Natural-data design and controls](nq_source_intake/LEARNING_DESIGN.md)

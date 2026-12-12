# Reproduce the continuous query comparison

Use Python 3.10 or newer with NumPy, Matplotlib and PyTorch. Run the commands from this folder. The packaged plot reads only the public JSON and aggregate grid. The CPU smoke check needs no GPU.

```sh
python plot_balance.py --output local-balance.png
python study.py
```

For a full rerun, choose a new directory and a CUDA environment. The launcher runs eight single-GPU cells sequentially on the selected device. Each cell fits 256 paired streams for one law, optimizer and disjoint block. A new run creates its own metadata and leaves the packaged aggregate results untouched.

```sh
python run_cells.py reproduction
python verify_balance.py reproduction
python replay_balance.py reproduction --output reproduction
python plot_balance.py reproduction --output reproduction/balance.png
```

An alternative is to copy study.py and INPUT.sha256 into a fresh directory and run each cell separately there. Set CUBLAS_WORKSPACE_CONFIG to :4096:8 before invoking CUDA. The interface is python study.py LAW OPT BLOCK with LAW in bind or linear, OPT in sgd or adam, and BLOCK in 0 or 1. Once all eight files exist, run the reducer from the original folder with the fresh directory as both positional input and the --output argument. Each cell refuses to overwrite a prior result.

The binary results contain only synthetic arrays. The public launcher validates the same training source with a portable manifest, omitting the private scheduler wrapper. Accelerator and library differences can affect individual trajectories. The published figure averages predictions on a descriptive 65 by 65 grid over all eight sign choices, 512 streams and both training recipes. SURFACES.npz separately stores mean logits at h=1 over five checkpoints for the four main models. It contains no individual fits.

Lean 4.23.0 and Mathlib v4.23.0 were used for the proof. With this Mathlib environment active, run Lean on OrbitBalance.lean with warnings as errors. The audit records its SHA-256 and all theorem dependencies.

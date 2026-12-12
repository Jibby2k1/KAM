# Reproduce the coordinate test

Use Python 3.10 or newer, NumPy, Matplotlib and PyTorch. From this folder, regenerate the figure and run the CPU smoke check.

```sh
python plot_offdiag.py --output local.png
python study.py
python entropy_floor.py
```

A full run requires CUDA. The launcher checks the training source and runs four single-GPU cells sequentially, with all heads trained inside each cell. Use a new output directory. The verifier independently reconstructs probabilities and all 56 intervals.

```sh
python run_cells.py reproduction
python verify_offdiag.py reproduction --report reproduction/OFFDIAG.json
python plot_offdiag.py reproduction/OFFDIAG.json --output reproduction/figure.png
```

For concurrent runs, copy study.py and INPUT.sha256 into a fresh directory and run one process per law and optimizer in that directory. Use CUBLAS_WORKSPACE_CONFIG=:4096:8. The command is python study.py LAW OPT with LAW in bind, square and OPT in sgd, adam. From the original folder, run the reducer with the completed directory as both its positional input and the --output argument.

The released source is the same study script used to train the models. The input manifest for local reproduction covers the training source only. Hardware and library changes can alter individual trajectories. The reported metrics use excess millinats per example, interaction ratio, calibration error and probability RMSE. The last two are in probability units.

Run Lean 4.23.0 under Mathlib v4.23.0 with warnings as errors on DiagonalTrap.lean to reproduce the certificate. The audit records the SHA-256 of the checked source and all theorem dependencies.

# Reproduce the orientation test

Use Python 3.10 or newer, NumPy, Matplotlib and PyTorch. From this folder, regenerate the figure and run the CPU smoke check.

```sh
python plot_orientation.py --output local.png
python study.py
python angle_cost.py
python bound.py
```

A full run requires CUDA. The launcher checks the training source and runs four single-GPU cells sequentially, with all heads trained inside each cell. Use a new output directory. The verifier independently reconstructs probabilities and all 54 intervals.

```sh
python run_cells.py reproduction
python verify_orientation.py reproduction --report reproduction/ORIENTATION.json
python plot_orientation.py reproduction/ORIENTATION.json --output reproduction/figure.png
```

For concurrent runs, copy `study.py` and `INPUT.sha256` into a fresh `reproduction/` directory. Run one process per law and optimizer there with LAW set to bind or radius and OPT set to sgd or adam.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python study.py "$LAW" "$OPT"
sha256sum "$LAW-$OPT.npz" > "$LAW-$OPT.sha256"
```

From the original folder run `python reduce_orientation.py reproduction --output reproduction` and use the verification and plotting commands above.

The original cells used PyTorch 2.8.0 with CUDA 12.8. The released source is the same study script used to train the models. The input manifest for local reproduction covers the training source only. Hardware and library changes can alter individual trajectories. The reported metrics use excess millinats per example, interaction ratio, calibration error and probability RMSE. The last two are in probability units.

Run Lean 4.23.0 under Mathlib v4.23.0 with warnings as errors on Orientation.lean to reproduce the certificate. The audit records the SHA-256 of the checked source and all theorem dependencies.

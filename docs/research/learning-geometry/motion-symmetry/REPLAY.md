# Reproduce the motion study

Use Python 3.12 with NumPy, PyTorch 2.7.1, Matplotlib and a Metal-capable Mac for the neural runs. The CPU analyses can be run separately. Download the [UCI archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) as har.zip in this directory. SHA-256 must be c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031. The nested ZIP files are read in memory.

Run in a scratch copy because the scripts write results in place. No raw data or participant-level outputs are included here.

```sh
python engine.py
python check.py
python eval.py
python motion.py train
python motion.py test
python information.py
python neural.py
python audit.py
python plot.py
```

The code uses paired seeds. Expect floating point and hardware variation. The Lean file requires Lean and Mathlib 4.23.0. Run it with warnings as errors. The information calculation weights participants equally. The projected table diagnostics printed by audit.py additionally average the smoothed table over group actions with equal row weights. These estimators differ.

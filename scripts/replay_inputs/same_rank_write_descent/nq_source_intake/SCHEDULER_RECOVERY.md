# Recover the scheduler submission directory

The six first basis submissions **54267343–54267348** exited in 2–3 seconds at the initial shell guard. All twelve stdout and stderr files were empty. No basis output directory was created. The wrapper binds its startup stage to Slurm’s submission directory before reading the role wire, loading any Python, or opening the model. The submission had set the job working directory while calling Slurm from the login directory.

The recovery calls Slurm from the exact protected training stage and sets that path explicitly as the job working directory. The fitting wrapper, materialization, role input hashes, underlying model, planned condition roster and numerical gates have their original registered bytes. The first job map is retained for audit. No optimizer or development job followed the stopped attempts. [Fixed fitting recipe](TRAINING_PROTOCOL.md) · [Verified materialization](materialization/RESULT.md)

| Archived seed | Reissued odd | Reissued SiLU |
| --- | ---: | ---: |
| 731201 | 54267850 | 54267851 |
| 731211 | 54267852 | 54267853 |
| 731221 | 54267854 | 54267855 |

Additional scheduler calls for fitting and development must use their registered submitting stage as well as a matching job work directory.

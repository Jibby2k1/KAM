# Owner-side replay

Use the authenticated Natural Questions frozen-reader stage and the ancestor environments named in the Slurm file. This run uses distinct owner-only source, log and result directories. It uses the same three fixed RTX PRO 6000 workers on a non-Bala account for each GPU phase. No internet or additional datasets are used.

Run the three generated fixtures with the frozen-reader and age-planner stages on Python's search path. They exercise shared host gradients, represented endpoints, complete roster custody, exact wins and failed decision cases. The twelve theorem statements use the [Lean replay](formal/PROOF_NOTE.md).

The geometry array takes the exact source manifest hash. It uses zero edited outcomes and reports only an execution receipt with coverage and categorical stops. Once the three raw Slurm task IDs complete, verify each task used one GPU on the registered partition, each complete exact execution digest, and the digest of each protected design tape. The independent CPU seal takes three job receipts, each with seed, exact task ID, execution hash and tape hash. A full seal authorizes the score phase. No subset is scored if qualification misses.

The score array takes the source manifest hash, the exact CPU seal job and its hash. It checks the complete endpoint design before scoring each article, including the frozen context and both represented edit signs. It also checks exact active full-model parity for one new endpoint at the shortest and longest input. The result is a protected tape. The final CPU grade takes the same seal plus three authenticated score task receipts and writes an aggregate-only report. The original acquisition, grading, and outcome records are not modified.

Submit in this order from the stage root.

    sbatch [one non-Bala GPU, three seeds] value_direction.sbatch geometry SOURCE_SHA
    sbatch [one CPU] value_direction.sbatch seal SOURCE_SHA SEED JOB EXEC_SHA TAPE_SHA [...]
    sbatch [one non-Bala GPU, three seeds] value_direction.sbatch score SOURCE_SHA SEAL_JOB SEAL_SHA
    sbatch [one CPU] value_direction.sbatch grade SOURCE_SHA SEAL_JOB SEAL_SHA SEED JOB EXEC_SHA TAPE_SHA [...]

The only result paths eligible for publication are the validated safe grade and its aggregate interpretation. Individual likelihoods, gradients, hidden states, endpoints, source IDs and answer tokens remain owner-protected. [Registered experiment and decisions](PROSPECT.md)

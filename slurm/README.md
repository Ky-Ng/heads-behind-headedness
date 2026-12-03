# slurm

`run_gpu.sbatch` is the one GPU launcher of this repository: `sbatch slurm/run_gpu.sbatch <script.py> [arguments]`, submitted from the repository root.
Slurm does not create the log folder, and a job submitted without it ends at once and leaves no log; `slurm/logs/` is therefore tracked (through `slurm/logs/.gitkeep`), its contents are not.
It asks for one GPU, 8 CPUs, 40 GB and 4 hours, loads `gcc/13.3.0` and `cuda/12.4.0`, sets `HF_HOME` and `TMPDIR` under `/scratch1/$USER`, and runs `uv run --no-sync python <script.py> [arguments]`; logs go to `slurm/logs/` (not tracked).
The account, the partition, the module names and the scratch paths are those of the authors' cluster and have to be changed elsewhere.

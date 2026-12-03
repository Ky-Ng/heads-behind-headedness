#!/bin/bash
# The one GPU launcher of this repository: runs a Python script on one GPU node.
#
#   sbatch slurm/run_gpu.sbatch <script.py> [arguments]
#
# Slurm does not create the log folder, and a job submitted without it ends without a log:
# slurm/logs/ is tracked for that reason (slurm/logs/.gitkeep).
#
#   sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --smoke 2
#   sbatch --job-name=translate slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --smoke 2
#
# Submit from the repository root. Any #SBATCH line below can be overridden on the sbatch command line
# (--time, --mem, --job-name, ...). The log goes to slurm/logs/<job name>-<job id>.out.
#
# --account and --partition are the values of the authors' cluster (USC CARC), and so are the module
# names and the /scratch1 paths below. Change them for another cluster.
#
# The environment has to exist already (`uv sync` on a login node). The job uses it as it is
# (`uv run --no-sync`), so that a job never changes packages under a checkout someone is working in.
# The Gemma experiment needs the gated model google/gemma-3-4b-it: accept its licence on the Hugging
# Face Hub and log in once with HF_HOME set as below, so that the token and the weights are under HF_HOME.
#
#SBATCH --account=robinjia_875
#SBATCH --partition=nlp_hiprio
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=slurm/logs/%x-%j.out

module purge
module load gcc/13.3.0
module load cuda/12.4.0

export PATH="$HOME/.local/bin:$PATH"          # uv
export HF_HOME=/scratch1/$USER/hf_cache       # model weights: large, re-downloadable, not backed up
export TMPDIR=/scratch1/$USER/tmp
mkdir -p "$HF_HOME" "$TMPDIR"

cd "$SLURM_SUBMIT_DIR" || exit 1
echo "[run_gpu.sbatch $(date '+%F %T')] job $SLURM_JOB_ID on $(hostname): python $*"

uv run --no-sync python "$@"

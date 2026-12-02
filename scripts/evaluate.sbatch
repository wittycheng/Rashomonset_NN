#!/bin/bash -l
# Evaluate a finished run on a SLURM cluster.
#
#   LOG_DIR=runs/Lora/CUB_lambda1_10m_seed1 sbatch scripts/evaluate.sbatch
#   LOG_DIR=... TASK=accuracy sbatch scripts/evaluate.sbatch
#
# Model and dataset options are read from $LOG_DIR/config.json.
# The #SBATCH lines and the "environment" block are written for UNC Longleaf.
#SBATCH --job-name=cbm-eval
#SBATCH --output=cbm-eval_%j.out
#SBATCH --error=cbm-eval_%j.err
#SBATCH -p l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00

set -euo pipefail

module purge
module load anaconda/2024.02 cuda/11.8
conda activate "${CONDA_ENV:-cbm-ensemble}"
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-.}"

: "${LOG_DIR:?Set LOG_DIR to the run directory to evaluate}"
TASK="${TASK:-all}"                # accuracy | similarity | shap | all

python -u -m cbm_ensemble.cli.evaluate \
  --log_dir "$LOG_DIR" \
  --task "$TASK" \
  --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
  "$@"

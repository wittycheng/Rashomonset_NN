#!/bin/bash -l
# Train an ensemble on a SLURM cluster.
#
#   sbatch scripts/train.sbatch                          # defaults below
#   EXP=Lora_random DATA_NAME=CUB sbatch scripts/train.sbatch
#
# The #SBATCH lines and the "environment" block are written for UNC Longleaf;
# adapt partition, QOS and module names to your cluster.
#SBATCH --job-name=cbm-train
#SBATCH --output=cbm-train_%j.out
#SBATCH --error=cbm-train_%j.err
#SBATCH -p l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 5-00:00:00

set -euo pipefail

# ----------------------------------------------------------------- environment
module purge
module load anaconda/2024.02 cuda/11.8
conda activate "${CONDA_ENV:-cbm-ensemble}"
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-.}"

# --------------------------------------------------------------- configuration
: "${CBM_DATA_ROOT:?Set CBM_DATA_ROOT to the directory that contains the dataset folders}"
EXP="${EXP:-Lora}"                 # Lora | Lora_random | X2C | random | C2Y
DATA_NAME="${DATA_NAME:-CUB}"      # CUB | Awa2 | cifar10 | CelebA | derm7pt
NUM_MODELS="${NUM_MODELS:-10}"
LAMBDA="${LAMBDA:-1}"              # weight of the concept loss
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
ALPHA_MIN="${ALPHA_MIN:-0.5}"
ALPHA_MAX="${ALPHA_MAX:-1.0}"
SEED="${SEED:-1}"
LOG_DIR="${LOG_DIR:-runs/${EXP}/${DATA_NAME}_lambda${LAMBDA}_${NUM_MODELS}m_seed${SEED}}"

python -u -m cbm_ensemble.cli.train \
  --exp "$EXP" \
  --dataname "$DATA_NAME" \
  --log_dir "$LOG_DIR" \
  --seed "$SEED" \
  --num_models "$NUM_MODELS" \
  --lambda_c_acc "$LAMBDA" \
  --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA" \
  --alpha_min "$ALPHA_MIN" --alpha_max "$ALPHA_MAX" \
  --batch_size 64 --lr 1e-4 --epochs 500 --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
  "$@"

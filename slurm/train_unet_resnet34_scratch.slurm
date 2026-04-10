#! /bin/bash
# ====================================
#SBATCH --job-name=polyp-unet-scratch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24GB
#SBATCH --time=0-08:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --output=slurm-%x-%j.out
# ====================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/ensf617-final-project}"
ENV_NAME="${ENV_NAME:-polyp-seg}"

cd "$PROJECT_DIR"
module load conda/base
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

python -u train.py --config configs/unet_resnet34_scratch.yaml
python -u evaluate.py --config configs/unet_resnet34_scratch.yaml --checkpoint runs/unet_resnet34_scratch/best.pt

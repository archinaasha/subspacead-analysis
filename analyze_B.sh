#!/bin/bash -l
#SBATCH --job-name=B_analysis
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
cd $WORK/SubspaceAD
python -u analyze_B.py --n_boot 2000 --out B_analysis

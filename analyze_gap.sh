#!/bin/bash -l
#SBATCH --job-name=rt_gap
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
cd $WORK/SubspaceAD
python -u analyze_gap.py --root rt --analysis rt_analysis --out rt_gap

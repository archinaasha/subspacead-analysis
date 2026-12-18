#!/bin/bash -l
#SBATCH --job-name=rt_analysis
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
cd $WORK/SubspaceAD
python -u analyze_rt.py --root rt --out rt_analysis --workers 8 --pose_hit_threshold 0.8

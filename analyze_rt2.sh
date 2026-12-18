#!/bin/bash -l
#SBATCH --job-name=rt2_analysis
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
cd $WORK/SubspaceAD
N=$(ls rt2/main_seed*/rt2_*.npz 2>/dev/null | wc -l)
if [ "$N" -ne 50 ]; then echo "expected 50 tables, found $N - stopping"; exit 1; fi
python -u analyze_rt2.py --root rt2 --out rt2_analysis --seeds 0 1 2 3 4 --n_boot 2000 --workers 8

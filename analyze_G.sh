#!/bin/bash -l
#SBATCH --job-name=G_analysis
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
set -euo pipefail   # after module/conda setup, which reference unset variables
cd $WORK/SubspaceAD
test -f rtF_analysis/per_category_seed.csv   # the built-in reproduction check must run, not be skipped
python -u analyze_G.py --root rtF --out rtG_analysis --f_analysis rtF_analysis/per_category_seed.csv --workers 8
echo "=== done $(date) ==="

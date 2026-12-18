#!/bin/bash -l
#SBATCH --job-name=F_analysis
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
set -euo pipefail   # after module/conda setup, which reference unset variables
cd $WORK/SubspaceAD
echo "=== strict checks of all 10 runs ==="
for S in 0 1 2 3 4; do
  python -u check_F.py --tables rtF/mvtec_ad_seed${S} --s0_ref "exp1_A1s/mvtec_ad_k1_seed${S}/*" --nn_ref "B/nn/mvtec_ad_k1_seed${S}/*" --full
  python -u check_F.py --tables rtF/visa_seed${S} --s0_ref "B/reconstruction/visa_k1_seed${S}/*" --nn_ref "B/nn/visa_k1_seed${S}/*" --full
done
echo "=== all checks passed; analysis ==="
python -u analyze_F.py --root rtF --out rtF_analysis --n_boot 2000 --workers 8
echo "=== done $(date) ==="

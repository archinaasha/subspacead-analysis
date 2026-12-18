#!/bin/bash -l
#SBATCH --job-name=rt_smoke
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1
cd $WORK/SubspaceAD
python -u restable.py --dataset_path $WORK/datasets/mvtec-ad --seed 0 \
  --eval_categories bottle screw --debug_limit 10 --outdir rt/smoke_seed0
python -u check_restable.py rt/smoke_seed0 0

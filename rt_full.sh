#!/bin/bash -l
#SBATCH --job-name=rt_full
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
SEED=$1
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1
cd $WORK/SubspaceAD
echo "=== seed $SEED: main table ==="
python -u restable.py --dataset_path $WORK/datasets/mvtec-ad --seed $SEED \
  --eval_categories screw hazelnut metal_nut capsule pill toothbrush zipper cable bottle leather \
  --outdir rt/main_seed$SEED
python -u check_restable.py rt/main_seed$SEED $SEED
echo "=== seed $SEED: known-pose control ==="
python -u restable.py --dataset_path $WORK/datasets/mvtec-ad --seed $SEED \
  --eval_categories screw toothbrush transistor capsule bottle metal_nut hazelnut \
  --normal_only --test_rot90 0 1 2 3 --outdir rt/ctrl_seed$SEED

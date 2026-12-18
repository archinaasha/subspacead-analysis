#!/bin/bash -l
#SBATCH --job-name=rt2_full
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
SEED=$1
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1
cd $WORK/SubspaceAD
python -u restable2.py --dataset_path $WORK/datasets/mvtec-ad --seed $SEED \
  --eval_categories screw hazelnut metal_nut capsule pill toothbrush zipper cable bottle leather \
  --outdir rt2/main_seed$SEED
python -u check_rt2.py rt2/main_seed$SEED $SEED

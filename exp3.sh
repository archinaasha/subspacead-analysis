#!/bin/bash -l
#SBATCH --job-name=exp3_rot
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
AUG=$1
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1
cd $WORK/SubspaceAD
for SEED in 0 1 2 3 4; do
  for ROT in 0 1 2 3; do
    python -u main.py --dataset_name mvtec_ad --dataset_path $WORK/datasets/mvtec-ad \
      --image_res 672 --k_shot 1 --layers="-12,-13,-14,-15,-16,-17,-18" \
      --model_ckpt facebook/dinov2-with-registers-giant \
      --aug_count $AUG --pca_ev 0.99 --seed $SEED --agg_method mean \
      --eval_categories metal_nut screw hazelnut --test_rot90 $ROT \
      --outdir exp3/aug${AUG}_rot${ROT}_seed${SEED}
  done
done

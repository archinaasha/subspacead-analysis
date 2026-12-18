#!/bin/bash -l
#SBATCH --job-name=exp1c_t95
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
for SEED in 5 6 7 8 9; do

    python -u main.py --dataset_name mvtec_ad --dataset_path $WORK/datasets/mvtec-ad \
      --image_res 672 --k_shot 1 --layers="-12,-13,-14,-15,-16,-17,-18" \
      --model_ckpt facebook/dinov2-with-registers-giant \
      --aug_count $AUG --pca_ev 0.95 --seed $SEED --agg_method mean \
      --eval_categories capsule pill toothbrush zipper \
      --outdir exp1c/aug${AUG}_tau95/mvtec_ad_k1_seed${SEED}

done

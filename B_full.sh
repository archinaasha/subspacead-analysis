#!/bin/bash -l
#SBATCH --job-name=B_full
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
DATASET=$1
DPATH=$2
METHOD=$3
if [ -z "$METHOD" ]; then echo "usage: B_full.sh DATASET DPATH METHOD"; exit 1; fi
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1
cd $WORK/SubspaceAD
nvidia-smi
for SEED in 0 1 2 3 4; do
  echo "=== B | $DATASET | $METHOD | seed $SEED | $(date) ==="
  python -u main.py \
    --dataset_name $DATASET --dataset_path $DPATH \
    --image_res 672 --k_shot 1 \
    --layers="-12,-13,-14,-15,-16,-17,-18" \
    --model_ckpt facebook/dinov2-with-registers-giant \
    --aug_count 30 --pca_ev 0.99 --seed $SEED --agg_method mean \
    --score_method $METHOD \
    --outdir B/${METHOD}/${DATASET}_k1_seed${SEED}
done
echo "=== done $(date) ==="

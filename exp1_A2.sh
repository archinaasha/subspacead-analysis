#!/bin/bash -l
#SBATCH --job-name=exp1_A2
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV

DATASET=$1
DPATH=$2

module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1

cd $WORK/SubspaceAD
nvidia-smi
for SEED in 0 1 2 3 4; do
  echo "=== $DATASET | seed $SEED | $(date) ==="
  python -u main.py \
    --dataset_name $DATASET --dataset_path $DPATH \
    --image_res 672 --k_shot 1 \
    --layers="-12,-13,-14,-15,-16,-17,-18" \
    --model_ckpt facebook/dinov2-with-registers-giant \
    --aug_count 0 --pca_dim_map kmap_A1.json --pca_ev 0.99 --seed $SEED --agg_method mean \
    --outdir exp1_A2/${DATASET}_k1_seed${SEED}
done
echo "=== done $(date) ==="

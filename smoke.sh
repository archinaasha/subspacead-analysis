#!/bin/bash -l
#SBATCH --job-name=subad_smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV

module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1

cd $WORK/SubspaceAD
nvidia-smi
python -u main.py \
  --dataset_name mvtec_ad \
  --dataset_path $WORK/datasets/mvtec-ad \
  --categories bottle \
  --image_res 672 --k_shot 1 \
  --layers="-12,-13,-14,-15,-16,-17,-18" \
  --model_ckpt facebook/dinov2-with-registers-giant \
  --aug_count 30 --pca_ev 0.99 --seed 42 --agg_method mean \
  --outdir smoke_test

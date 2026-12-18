#!/bin/bash -l
#SBATCH --job-name=smoke_F
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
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
python -u restableF.py --dataset_name mvtec_ad --dataset_path $WORK/datasets/mvtec-ad --seed 0 \
  --eval_categories bottle screw --outdir rtF/smoke_mvtec
python -u restableF.py --dataset_name visa --dataset_path $WORK/datasets/VisA_pytorch/1cls --seed 0 \
  --eval_categories candle pcb3 --debug_limit 20 --outdir rtF/smoke_visa
echo "=== checks ==="
python -u check_F.py --tables rtF/smoke_mvtec --s0_ref 'exp1_A1s/mvtec_ad_k1_seed0/*' --nn_ref 'B/nn/mvtec_ad_k1_seed0/*'
python -u check_F.py --tables rtF/smoke_visa --s0_ref 'B/reconstruction/visa_k1_seed0/*' --nn_ref 'B/nn/visa_k1_seed0/*'
cat rtF/smoke_mvtec/rtF_screw.json rtF/smoke_visa/rtF_pcb3.json
echo "=== done $(date) ==="

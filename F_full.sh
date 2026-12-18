#!/bin/bash -l
#SBATCH --job-name=F_full
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
DATASET=$1
DPATH=$2
SEED=$3
if [ -z "$SEED" ]; then echo "usage: F_full.sh DATASET DPATH SEED"; exit 1; fi
if [ "$DATASET" = "mvtec_ad" ]; then S0REF="exp1_A1s/mvtec_ad_k1_seed${SEED}/*"; else S0REF="B/reconstruction/visa_k1_seed${SEED}/*"; fi
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1
cd $WORK/SubspaceAD
nvidia-smi
python -u restableF.py --dataset_name $DATASET --dataset_path $DPATH --seed $SEED --outdir rtF/${DATASET}_seed${SEED}
echo "=== checks ==="
python -u check_F.py --tables rtF/${DATASET}_seed${SEED} --s0_ref "$S0REF" --nn_ref "B/nn/${DATASET}_k1_seed${SEED}/*"
echo "=== done $(date) ==="

#!/bin/bash -l
#SBATCH --job-name=smoke_B
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
module load python/3.12-conda
eval "$(conda shell.bash hook)"
conda activate subad
export HF_HOME=$WORK/hf_cache
export HF_HUB_OFFLINE=1
cd $WORK/SubspaceAD
for METHOD in reconstruction nn; do
  echo "=== smoke | $METHOD | $(date) ==="
  python -u main.py \
    --dataset_name mvtec_ad --dataset_path $WORK/datasets/mvtec-ad \
    --image_res 672 --k_shot 1 \
    --layers="-12,-13,-14,-15,-16,-17,-18" \
    --model_ckpt facebook/dinov2-with-registers-giant \
    --aug_count 30 --pca_ev 0.99 --seed 0 --agg_method mean \
    --eval_categories bottle screw --score_method $METHOD \
    --outdir B/smoke_$METHOD
done
echo "=== checks ==="
grep -h "NN memory bank" B/smoke_nn/*/run.log
python - <<'PY'
import glob
import numpy as np, pandas as pd
old = pd.read_csv(glob.glob("exp1_A1s/mvtec_ad_k1_seed0/*/scores_bottle.csv")[0])
rec = pd.read_csv(glob.glob("B/smoke_reconstruction/*/scores_bottle.csv")[0])
nn = pd.read_csv(glob.glob("B/smoke_nn/*/scores_bottle.csv")[0])
m = rec.merge(old, on="path", suffixes=("_new", "_old"))
print(f"bottle reconstruction vs exp1_A1s: rows {len(rec)}/{len(old)}, matched {len(m)}, "
      f"labels equal {bool((m.label_new == m.label_old).all())}, max |score diff| {np.abs(m.score_new - m.score_old).max():.2e}")
print(f"bottle nn: rows {len(nn)}, same images {set(nn.path) == set(old.path)}, "
      f"score range {nn.score.min():.4f}..{nn.score.max():.4f}, NaN {int(nn.score.isna().sum())}")
for f in sorted(glob.glob("B/smoke_*/*/benchmark_results.csv")):
    print(f.split("/")[1]); print(pd.read_csv(f).to_string(index=False))
PY
echo "=== done $(date) ==="

# SubspaceAD: reproduction and controlled analysis

Seminar project on **SubspaceAD** (Lendering et al., *SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling*, CVPR 2026). The project reproduces the paper's 1-shot results and then runs controlled experiments on what drives its performance: rotation augmentation, the choice of normality model (subspace residual vs nearest neighbour vs local reconstruction), and how patch scores are pooled into an image score.

This repository is a modified copy of the [official SubspaceAD code](https://github.com/CLendering/SubspaceAD) (Apache-2.0). The original README is kept as `README_SubspaceAD_original.md`. All changes to original files are listed below and in `CHANGES_vs_upstream.diff`.

## Key results (1-shot, seeds 0–4, image AUROC in %)

| Result | MVTec AD | VisA |
| --- | --- | --- |
| Reproduction (paper) | 95.9 ± 1.2 (97.1) | 92.5 (93.4) |
| Without rotation augmentation | 92.9 | 90.5 |
| Without augmentation, subspace size matched to the augmented model | 92.9 | – |
| Nearest neighbour − SubspaceAD (same features, top-1 % pooling) | +1.17 [+0.45, +1.93] | −1.73 [−2.58, −0.85] |
| Gain from choosing the pooling scale by true defect size (upper bound, 6 scales) | +0.24 | +0.62 |

- Pixel AUROC reproduces the paper exactly (97.5 / 98.2).
- The +3.0 augmentation gain on MVTec AD comes mostly from one category (screw, 50.0 → 87.0). Four defect types (capsule squeeze, toothbrush defective, zipper squeezed_teeth, pill scratch) are worse with augmentation in 5 of 5 seeds; 17 of 20 comparisons on unused seeds 5–9 confirm this.
- More flexible local reconstruction (ridge on k = 2–50 nearest neighbours) improves patch-level detection and AU-PRO but not image AUROC; an exact pair decomposition shows the image-level change is churn between fixed and broken pairs.
- Intervals are 95 % paired-bootstrap intervals (2000 replicates over seeds and test images).

## Changes to the original code

All new options are off by default; with default arguments the code reproduces the official per-category results exactly.

| File | Change |
| --- | --- |
| `main.py` | `np.trapz` → `np.trapezoid` (NumPy 2); per-image score export `scores_<category>.csv`; options below wired in; nearest-neighbour memory bank recorded from the PCA's second pass |
| `src/subspacead/config.py` | new options `--pca_dim_map`, `--test_rot90`, `--eval_categories`; new score methods `ppca`, `nn` |
| `src/subspacead/core/pca.py` | stores `sigma2` (mean discarded eigenvalue) for the PPCA score |
| `src/subspacead/post_process/scoring.py` | `ppca` score (Hotelling T² + residual / σ²); `nn` score (1 − max cosine similarity to the memory bank) |

New options:

- `--pca_dim_map file.json` sets the PCA rank per category and seed (rank-matched control).
- `--test_rot90 k` rotates test images and masks by 90·k degrees.
- `--eval_categories ...` evaluates only some categories while keeping the random draws in sync (note: rotation draws are not replayed, so only the first category matches a full run exactly).
- `--score_method ppca|nn` selects the new scorers.

## Experiments and scripts

Job scripts (`*.sh`) are SLURM jobs for the FAU NHR TinyGPU cluster; paths and module names need adapting elsewhere.

| Experiment | Question | Scripts | Results |
| --- | --- | --- | --- |
| Reproduction | Does the official code reproduce the paper? | `repro.sh`, `smoke.sh` | `raw_run_results.tar.gz` (`repro/`) |
| Exp. 1 | Is the augmentation gain a subspace-size effect? (A0 no aug, A1 aug, A2 rank-matched) | `exp1_A0.sh`, `exp1_A0s.sh`, `exp1_A1s.sh`, `exp1_A2.sh` | raw archive |
| Exp. 1b + confirmation | Which defect types does augmentation hide? Confirmation on seeds 5–9 | `defect.py`, `exp1c.sh`, `exp1c_t95.sh` | `defect_1b_results.csv`, raw archive |
| Exp. 2 | Do a tighter subspace (τ = 0.95) or a PPCA score recover them? | `exp2_tau95.sh`, `exp2_ppca.sh` | `defects_exp1_A1s_vs_exp2_*.csv` |
| Exp. 3 + pilot | Do exact test rotations explain the screw failure? | `exp3.sh`, `tta.py` | raw archive |
| Context-conditioned subspaces | Does choosing each region's pose from its surroundings help? | `restable.py`, `rt_full.sh`, `smoke_rt.sh`, `check_restable.py`, `analyze_rt.py` | `rt_analysis/` |
| Patch-level check | Do separate pose subspaces see more hidden-defect patches? | `analyze_gap.py` | `rt_gap/` |
| Mechanism study | Centering, covariance or rank as the cause? | `restable2.py`, `rt2_full.sh`, `smoke_rt2.sh`, `check_rt2.py`, `analyze_rt2.py` | `rt2_analysis/` |
| Exp. B | Matched nearest-neighbour baseline | `patch_nn.py`, `B_full.sh`, `smoke_B.sh`, `check_visa.py`, `analyze_B.py` | `B_analysis/` |
| Protocol F | Local reconstruction between subspace and nearest neighbour | `restableF.py`, `F_full.sh`, `smoke_F.sh`, `check_F.py`, `analyze_F.py` | `rtF_analysis/` |
| Protocol G | Why do patch-level gains not reach image level? | `analyze_G.py` | `rtG_analysis/` |
| Protocol H | How much can choosing the pooling scale gain? | `analyze_H.py` | `rtH_analysis/` |

Other files: `fuse.py` (exploratory score fusion, not pursued), `check2.py` (auxiliary check). `raw_run_results.tar.gz` holds the per-run, per-category result CSVs of all experiment folders.

The patch-score tables used by Protocols F–H (`rtF/*.npz`, several GB) are not included; `restableF.py` regenerates them.

## Method notes

- Every experiment had its question, variants and decision rule fixed before running.
- Every new code path first had to reproduce the official scores exactly (smoke tests); every analysis script was validated on synthetic data with planted effects and planted nulls.
- Development categories (10 MVTec AD) were separated from held-out data; MVTec AD 2 was not used.

## Limitations

One backbone (DINOv2-G with registers, 672 px), 1-shot only, one augmentation type (rotation). Image AUROC of the reproduction is 0.9–1.2 points below the paper. MVTec AD and VisA informed the experimental design, so conclusions are confirmed only where stated.

## Setup

Follow `README_SubspaceAD_original.md` for installation and data preparation. Example (the official 1-shot command with the new nearest-neighbour scorer):

```
python main.py \
    --dataset_name mvtec_ad \
    --dataset_path datasets/mvtec-ad \
    --categories bottle \
    --model_ckpt facebook/dinov2-with-registers-giant \
    --image_res 672 \
    --k_shot 1 \
    --aug_count 30 \
    --pca_ev 0.99 \
    --score_method nn \
    --outdir results/nn_bottle
```

## License and credit

Original code: Copyright the SubspaceAD authors, Apache License 2.0 (`LICENSE`). Modifications are listed above, in `NOTICE_MODIFICATIONS.md` and in `CHANGES_vs_upstream.diff`. If you use this code, please cite the original paper:

```
@inproceedings{lendering2026subspacead,
  title={SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling},
  author={Lendering, Camile and Akdag, Erkut and Bondarev, Egor},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={28557--28566},
  year={2026}
}
```

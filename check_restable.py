import glob, os, sys, numpy as np, pandas as pd
from src.subspacead.post_process.scoring import post_process_map
from src.subspacead.utils.common import topk_mean
outdir, seed = sys.argv[1], int(sys.argv[2])
def official(root, cat):
    f = glob.glob(f"{root}/mvtec_ad_k1_seed{seed}/*/scores_{cat}.csv")
    return dict(zip(*pd.read_csv(f[0])[["path", "score"]].values.T)) if f else {}
for npz in sorted(glob.glob(f"{outdir}/restable_*_rot0.npz")):
    d = np.load(npz); cat = os.path.basename(npz)[9:-9]
    h, w = d["grid"]; R = d["R"]; cols = list(d["col_names"])
    j_aug, j0 = cols.index("aug_tau99"), cols.index("rot000")
    gpu_v0 = np.array([topk_mean(post_process_map(R[i, :, j_aug].reshape(h, w), 672), 0.01) for i in range(len(R))])
    gpu_v1 = np.array([topk_mean(post_process_map(R[i, :, j0].reshape(h, w), 672), 0.01) for i in range(len(R))])
    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
    A1, A0 = official("exp1_A1s", cat), official("exp1_A0s", cat)
    paths = list(d["paths"])
    a1 = np.array([A1.get(p, np.nan) for p in paths]); a0 = np.array([A0.get(p, np.nan) for p in paths])
    print(f"{cat:11s} n={len(R):4d} | GPU vs official path: V0 {rel(gpu_v0, d['check_v0']):.1e}, V1 {rel(gpu_v1, d['check_v1']):.1e}"
          f" | V1 vs exp1_A0s: {rel(d['check_v1'], a0) if not np.isnan(a0).any() else 'no match'}"
          f" | V0 vs exp1_A1s: {rel(d['check_v0'], a1) if not np.isnan(a1).any() else 'no match'}")
print("Expected: GPU vs official ~1e-5 or smaller; V1 vs exp1_A0s ~0; V0 vs exp1_A1s ~0 if the rotation draws were reproduced.")

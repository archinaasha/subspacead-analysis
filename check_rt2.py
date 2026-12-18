import glob, os, sys, numpy as np, pandas as pd
from src.subspacead.post_process.scoring import post_process_map
from src.subspacead.utils.common import topk_mean
outdir, seed = sys.argv[1], int(sys.argv[2])
score = lambda m, h, w: topk_mean(post_process_map(m.reshape(h, w), 672), 0.01)
rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
for npz in sorted(glob.glob(f"{outdir}/rt2_*.npz")):
    d = np.load(npz); cat = os.path.basename(npz)[4:-4]; h, w = d["grid"]; cols = list(d["col_names"]); paths = list(d["paths"])
    R = d["R"]
    b0 = np.array([score(R[i, :, cols.index("B0")], h, w) for i in range(len(R))])
    m5 = np.array([score(R[i, :, cols.index("M5")], h, w) for i in range(len(R))])
    f = glob.glob(f"exp1_A1s/mvtec_ad_k1_seed{seed}/*/scores_{cat}.csv")
    A1 = dict(zip(*pd.read_csv(f[0])[["path", "score"]].values.T)) if f else {}
    a1 = np.array([A1.get(p, np.nan) for p in paths])
    oldf = f"rt/main_seed{seed}/restable_{cat}_rot0.npz"
    if os.path.exists(oldf):
        old = np.load(oldf); idx = {p: i for i, p in enumerate(old["paths"])}
        v2 = np.array([score(old["R"][idx[p], :, 2:].min(1), h, w) for p in paths])
        m5_txt = f"{rel(m5, v2):.1e}"
    else:
        m5_txt = "no old table"
    print(f"{cat:11s} n={len(R):4d} | B0 GPU vs official {rel(b0, d['check_b0']):.1e} | B0 vs exp1_A1s "
          f"{rel(d['check_b0'], a1) if not np.isnan(a1).any() else 'no match'} | M5 vs old V2 {m5_txt}")
print("Expected: B0 GPU vs official ~1e-6; B0 vs exp1_A1s 0.0; M5 vs old V2 ~1e-4 or smaller.")

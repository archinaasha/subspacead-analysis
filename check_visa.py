import glob
import numpy as np, pandas as pd
cols = ["Image AUROC", "Image AUPR", "Pixel AUROC", "AU-PRO"]
worst = {c: 0.0 for c in cols}
for s in range(5):
    a = pd.read_csv(glob.glob(f"repro/visa_k1_seed{s}/*/benchmark_results.csv")[0])
    b = pd.read_csv(glob.glob(f"B/reconstruction/visa_k1_seed{s}/*/benchmark_results.csv")[0])
    a, b = a[a.Category != "Average"], b[b.Category != "Average"]
    m = a.merge(b, on="Category", suffixes=("_old", "_new"))
    d = {c: float(np.abs(m[c + "_old"] - m[c + "_new"]).max()) for c in cols}
    for c in cols:
        worst[c] = max(worst[c], d[c])
    print(f"seed {s}: categories {len(a)}/{len(b)} matched {len(m)} | max |diff| " + "  ".join(f"{c} {d[c]:.1e}" for c in cols))
print("worst over seeds: " + "  ".join(f"{c} {worst[c]:.1e}" for c in cols))

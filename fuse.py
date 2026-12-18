import glob, os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
base, runs = sys.argv[1], sys.argv[2:]
def load(root):
    out = {}
    for f in glob.glob(f"{root}/mvtec_ad_k1_seed*/*/scores_*.csv"):
        seed = int(f.split("_k1_seed")[1].split("/")[0]); cat = os.path.basename(f)[7:-4]
        df = pd.read_csv(f); df["defect"] = df["path"].map(lambda p: os.path.basename(os.path.dirname(p)))
        out[(cat, seed)] = df
    return out
B = load(base); R = [load(r) for r in runs]
cat_rows, rows = [], []
for key, dfb in B.items():
    if not all(key in r for r in R): continue
    for r in R: assert list(r[key]["path"]) == list(dfb["path"]), f"order differs {key}"
    fused = np.exp(np.mean([np.log(np.maximum(r[key]["score"].values, 1e-12)) for r in R], axis=0))
    cat, seed = key
    cat_rows.append((cat, seed, roc_auc_score(dfb["label"], dfb["score"])*100, roc_auc_score(dfb["label"], fused)*100))
    for d in sorted(set(dfb["defect"]) - {"good"}):
        m = dfb["defect"].isin(["good", d]).values; y = (dfb["defect"].values[m] == d).astype(int)
        rows.append((cat, d, seed, roc_auc_score(y, dfb["score"].values[m])*100, roc_auc_score(y, fused[m])*100))
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
c = pd.DataFrame(cat_rows, columns=["category", "seed", "base", "fused"])
seeds = c.groupby("seed")[["base", "fused"]].mean()
print(f"== base = {base} | fused = geometric mean of {runs} ==")
print(f"mean I-AUROC over categories: base {seeds['base'].mean():.2f} ± {seeds['base'].std():.2f}   fused {seeds['fused'].mean():.2f} ± {seeds['fused'].std():.2f}   ({len(seeds)} seeds)")
cc = c.groupby("category")[["base", "fused"]].mean(); cc["diff"] = cc["fused"] - cc["base"]
print(cc.sort_values("diff").round(1).to_string())
r = pd.DataFrame(rows, columns=["category", "defect", "seed", "base", "fused"])
r["worse"] = (r["fused"] < r["base"]).astype(int)
g = r.groupby(["category", "defect"]).agg(base=("base", "mean"), fused=("fused", "mean"), worse=("worse", "sum"), seeds=("seed", "count"))
g["diff"] = g["fused"] - g["base"]; g = g.sort_values("diff")
print("\n== defect types changing by more than 1 point ==")
print(g[g["diff"].abs() > 1].round(1).to_string())
print(f"\n{len(g)} defect types; fused worse by >1: {(g['diff'] < -1).sum()}; better by >1: {(g['diff'] > 1).sum()}")

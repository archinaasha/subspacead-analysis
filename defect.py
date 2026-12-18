import glob, os, sys, statistics as st, pandas as pd
from sklearn.metrics import roc_auc_score
A, B = sys.argv[1], sys.argv[2]
def load(root):
    out = {}
    for f in glob.glob(f"{root}/mvtec_ad_k1_seed*/*/scores_*.csv"):
        seed = int(f.split("_k1_seed")[1].split("/")[0]); cat = os.path.basename(f)[7:-4]
        df = pd.read_csv(f); df["defect"] = df["path"].map(lambda p: os.path.basename(os.path.dirname(p)))
        out[(cat, seed)] = df
    return out
da, db = load(A), load(B)
cat_rows, rows = [], []
for (cat, seed), dfa in da.items():
    dfb = db.get((cat, seed))
    if dfb is None: continue
    assert list(dfa["path"]) == list(dfb["path"]), f"image order differs for {cat} seed {seed}"
    cat_rows.append((cat, seed, roc_auc_score(dfa["label"], dfa["score"])*100, roc_auc_score(dfb["label"], dfb["score"])*100))
    for d in sorted(set(dfa["defect"]) - {"good"}):
        m = dfa["defect"].isin(["good", d]); y = (dfa.loc[m, "defect"] == d).astype(int)
        rows.append((cat, d, seed, roc_auc_score(y, dfa.loc[m, "score"])*100, roc_auc_score(y, dfb.loc[m, "score"])*100, int(y.sum())))
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
c = pd.DataFrame(cat_rows, columns=["category", "seed", "A", "B"]).groupby("category")[["A", "B"]].mean()
c["diff"] = c["B"] - c["A"]
print(f"== Category I-AUROC: A = {A}, B = {B} ==")
print(c.sort_values("diff").round(1).to_string())
print(f"mean over categories: A {c['A'].mean():.2f}  B {c['B'].mean():.2f}")
r = pd.DataFrame(rows, columns=["category", "defect", "seed", "A", "B", "n"])
r["B_worse"] = (r["B"] < r["A"]).astype(int)
g = r.groupby(["category", "defect"]).agg(n=("n", "first"), seeds=("seed", "count"), A=("A", "mean"), B=("B", "mean"), B_worse=("B_worse", "sum"))
g["diff"] = g["B"] - g["A"]; g = g.sort_values("diff")
print(f"\n== Defect types where B differs from A by more than 1 point ==")
print(g[g["diff"].abs() > 1].round(1).to_string())
print(f"\n{len(g)} defect types; B worse by >1: {(g['diff'] < -1).sum()}; B better by >1: {(g['diff'] > 1).sum()}")
out = f"defects_{os.path.basename(A.rstrip('/'))}_vs_{os.path.basename(B.rstrip('/'))}.csv"
g.round(2).to_csv(out); print("full table saved to", out)

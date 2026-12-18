import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
def load(d, cat):
    f = glob.glob(f"{d}/*/scores_{cat}.csv"); return pd.read_csv(f[0]) if f else None
rows = []
for cat in ["hazelnut", "metal_nut", "screw"]:
    for s in range(5):
        r = [load(f"exp3/aug0_rot{k}_seed{s}", cat) for k in range(4)]
        a = load(f"exp3/aug30_rot0_seed{s}", cat)
        if any(x is None for x in r) or a is None: continue
        for x in r[1:]: assert list(x["path"]) == list(r[0]["path"])
        assert list(a["path"]) == list(r[0]["path"])
        y = r[0]["label"].values; S = np.stack([x["score"].values for x in r])
        defect = r[0]["path"].map(lambda p: os.path.basename(os.path.dirname(p))).values
        res = {"no aug, 0°": S[0], "no aug, min over 4 rotations": S.min(0), "aug, 0°": a["score"].values}
        for name, sc in res.items():
            rows.append((cat, s, name, "ALL", roc_auc_score(y, sc) * 100))
            for d in sorted(set(defect) - {"good"}):
                m = np.isin(defect, ["good", d]); rows.append((cat, s, name, d, roc_auc_score((defect[m] == d).astype(int), sc[m]) * 100))
        best = S.argmin(0)
        print(f"{cat:9s} seed {s}: rotation picked for normal images {np.bincount(best[y==0], minlength=4)}, for defects {np.bincount(best[y==1], minlength=4)}")
df = pd.DataFrame(rows, columns=["category", "seed", "method", "defect", "auroc"])
t = df.pivot_table(index=["category", "defect"], columns="method", values="auroc", aggfunc="mean")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print("\n== I-AUROC (ALL) and per-defect AUROC, mean over seeds ==")
print(t[["no aug, 0°", "no aug, min over 4 rotations", "aug, 0°"]].round(1).to_string())

import re, glob, os, statistics as st
import pandas as pd
from sklearn.metrics import roc_auc_score
pat = r"(\S+) Results \| I-AUROC: ([\d.]+) \| I-AUPR: ([\d.]+) \| P-AUROC: ([\d.]+) \| AU-PRO: ([\d.]+)"
def rows(f): return [m.groups() for l in open(f) for m in [re.search(pat, l)] if m]
def overall(f, n):
    r = rows(f); s = [r[i:i+n] for i in range(0, len(r), n) if len(r[i:i+n]) == n]
    if not s: return "no complete seed yet"
    out = []
    for j in range(1, 5):
        v = [sum(float(x[j]) for x in q) / n * 100 for q in s]
        out.append(f"{st.mean(v):5.1f} ± {st.stdev(v) if len(v) > 1 else 0:3.1f}")
    return "  ".join(out) + f"   ({len(s)} seeds)"
def one(pattern):
    f = sorted(glob.glob(pattern)); return f[-1] if f else None
print("== Overall: I-AUROC  I-AUPR  P-AUROC  AU-PRO ==")
for name, pattern, n in [("MVTec A1 (paper setup)", "logs/subad_repro_1909393.out", 15),
                         ("MVTec tau=0.95", "logs/exp2_tau95_1910044.out", 15),
                         ("VisA tau=0.95", "logs/exp2_tau95_1910302.out", 12),
                         ("MVTec PPCA score", "logs/exp2_ppca_*.out", 15),
                         ("VisA A1 (reproduction)", "logs/subad_repro_1909394.out", 12),
                         ("VisA A0 (no aug)", "logs/exp1_A0_1910046.out", 12)]:
    f = one(pattern); print(f"{name:24s}", overall(f, n) if f else "log not found")
def load(root):
    out = {}
    for f in glob.glob(f"{root}/mvtec_ad_k1_seed*/*/scores_*.csv"):
        seed = int(f.split("_k1_seed")[1].split("/")[0]); cat = os.path.basename(f)[7:-4]
        df = pd.read_csv(f); df["defect"] = df["path"].map(lambda p: os.path.basename(os.path.dirname(p)))
        out[(cat, seed)] = df
    return out
def dauc(df, d):
    m = df["defect"].isin(["good", d]); y = (df.loc[m, "defect"] == d).astype(int)
    return roc_auc_score(y, df.loc[m, "score"]) * 100
TARGETS = [("capsule", "squeeze"), ("toothbrush", "defective"), ("zipper", "squeezed_teeth"), ("pill", "scratch")]
print("\n== Confirmation on new seeds 5-9 (pre-registered: aug worse on these 4 defects) ==")
c0, c1 = load("exp1c/aug0"), load("exp1c/aug30")
for cat, d in TARGETS:
    seeds = sorted(s for (c, s) in c0 if c == cat and (c, s) in c1)
    if not seeds: print(f"{cat:10s} {d:15s} no finished seeds yet"); continue
    a0 = [dauc(c0[(cat, s)], d) for s in seeds]; a1 = [dauc(c1[(cat, s)], d) for s in seeds]
    worse = sum(x1 < x0 for x0, x1 in zip(a0, a1))
    print(f"{cat:10s} {d:15s} no aug {st.mean(a0):5.1f}  aug {st.mean(a1):5.1f}  diff {st.mean(a1)-st.mean(a0):+5.1f}  "
          f"worse in {worse}/{len(seeds)} seeds  (seeds {seeds})")
print("\n== Do the remedies recover the hidden defects? (seeds 0-4, defect AUROC) ==")
runs = {"no aug (A0s)": "exp1_A0s", "aug (A1s)": "exp1_A1s", "aug tau=0.95": "exp2_tau95", "aug PPCA": "exp2_ppca"}
L = {k: load(v) for k, v in runs.items()}
print(f"{'':26s}" + "".join(f"{k:>15s}" for k in runs))
for cat, d in TARGETS:
    cells = []
    for k in runs:
        v = [dauc(L[k][(cat, s)], d) for s in range(5) if (cat, s) in L[k]]
        cells.append(f"{st.mean(v):9.1f} ({len(v)})" if v else f"{'-':>15s}")
    print(f"{cat + ' ' + d:26s}" + "".join(f"{c:>15s}" for c in cells))

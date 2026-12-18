"""Step 1: patch-level masking check on the existing residual tables (CPU only)."""
import argparse, glob, os
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="rt"); ap.add_argument("--analysis", default="rt_analysis")
    ap.add_argument("--out", default="rt_gap"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    rows, grows = [], []
    for s in args.seeds:
        for f in sorted(glob.glob(f"{args.root}/main_seed{s}/restable_*_rot0.npz")):
            cat = os.path.basename(f)[9:-9]; d = np.load(f)
            R = d["R"].astype(np.float64); cols = list(d["col_names"])
            v0 = R[:, :, cols.index("aug_tau99")]
            v2 = R[:, :, 2:].min(2)
            labels, defects = d["labels"], d["defects"]
            m48 = d["masks48"].reshape(len(R), -1) >= 0.5
            ref0 = np.sort(v0[labels == 0].ravel()); ref2 = np.sort(v2[labels == 0].ravel())
            u0 = np.searchsorted(ref0, v0, side="right") / ref0.size
            u2 = np.searchsorted(ref2, v2, side="right") / ref2.size
            t0, t2 = np.quantile(ref0, 0.99), np.quantile(ref2, 0.99)
            g_rel = (v2 - v0) / np.maximum(v2, 1e-12)
            gn = g_rel[labels == 0].ravel()
            grows.append(dict(seed=s, category=cat, defect="(normal patches)", n_patches=gn.size,
                              g_median=np.median(gn), g_pos=(gn > 0).mean()))
            for dname in sorted(set(defects) - {"good"}):
                sel = (defects == dname)[:, None] & m48
                if sel.sum() == 0:
                    continue
                dlt = (u2 - u0)[sel]; gd = g_rel[sel]
                rows.append(dict(seed=s, category=cat, defect=dname, n_patches=int(sel.sum()),
                                 delta_mean=dlt.mean(), delta_pos=(dlt > 0).mean(),
                                 det_v0=(v0[sel] > t0).mean(), det_v2=(v2[sel] > t2).mean()))
                grows.append(dict(seed=s, category=cat, defect=dname, n_patches=int(sel.sum()),
                                  g_median=np.median(gd), g_pos=(gd > 0).mean()))
            print(f"  seed {s} {cat} done", flush=True)
    r = pd.DataFrame(rows); g = pd.DataFrame(grows)
    r.to_csv(f"{args.out}/delta_per_defect_seed.csv", index=False); g.to_csv(f"{args.out}/gap_per_defect_seed.csv", index=False)
    pdf = pd.read_csv(f"{args.analysis}/per_defect.csv").set_index(["category", "defect"])
    hidden = set(pdf.index[(pdf["V0"] - pdf["V1"]) < -1])
    print("\nDefect types hidden by augmentation in these runs (V0 worse than V1 by > 1 point):")
    print("  " + ", ".join(f"{c}/{d}" for c, d in sorted(hidden)))
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    t = r.groupby(["category", "defect"]).agg(n_patches=("n_patches", "mean"), delta_mean=("delta_mean", "mean"),
                                              delta_pos=("delta_pos", "mean"), det_v0=("det_v0", "mean"),
                                              det_v2=("det_v2", "mean"))
    gg = g.groupby(["category", "defect"]).agg(g_median=("g_median", "mean"), g_pos=("g_pos", "mean"))
    t = t.join(gg)
    t["hidden_by_aug"] = [k in hidden for k in t.index]
    t = t.sort_values("delta_mean", ascending=False)
    t.round(3).to_csv(f"{args.out}/delta_summary.csv")
    print("\n== Per defect type (mean over seeds), sorted by Delta ==")
    print("delta_mean > 0: merged model makes defect patches look more normal; det_*: share of defect patches above"
          " the 99th normal percentile; g_*: relative geometric gap (> 0: merged fits better than every pose subspace)")
    print(t.round(3).to_string())
    print("\n== Geometric gap: normal vs defect patches, per category (mean over seeds) ==")
    gc = g.assign(kind=np.where(g.defect == "(normal patches)", "normal", "defect")) \
          .groupby(["category", "kind"]).g_median.mean().unstack()
    print(gc.round(3).to_string())
    print("\n== Prediction check (fixed in advance) ==")
    hid = t[t.hidden_by_aug]; rest = t[~t.hidden_by_aug]
    print(f"  mean Delta, hidden defect types:  {hid.delta_mean.mean():+.3f}  (n = {len(hid)})")
    print(f"  mean Delta, all other types:      {rest.delta_mean.mean():+.3f}  (n = {len(rest)})")
    if len(hid):
        rank = t.delta_mean.rank(ascending=False)
        print(f"  ranks of hidden types among {len(t)} (1 = largest Delta): {sorted(int(x) for x in rank[t.hidden_by_aug])}")
    print(f"\nSaved in {args.out}")


if __name__ == "__main__":
    main()

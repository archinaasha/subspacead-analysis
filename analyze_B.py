"""Experiment B analysis (protocol frozen 15 Dec 2026): SubspaceAD (PCA residual) vs NN (cosine 1-NN), matched pipeline.

Image level (I-AUROC, I-AUPR): paired bootstrap over seeds and test images (stratified by label, the same images for
both scorers and all seeds), per dataset and subset. Pixel level (P-AUROC, AU-PRO): no maps were saved, so only paired
per-seed differences from benchmark_results.csv (stored rounded to 4 decimals). Image metrics are recomputed at full precision. Wording: interval includes 0 -> "comparable", else the direction.
"""
import argparse, glob, os, re
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

ROOTS = {("mvtec_ad", "pca"): "exp1_A1s/mvtec_ad_k1_seed{s}", ("mvtec_ad", "nn"): "B/nn/mvtec_ad_k1_seed{s}",
         ("visa", "pca"): "B/reconstruction/visa_k1_seed{s}", ("visa", "nn"): "B/nn/visa_k1_seed{s}"}
N_CATS = {"mvtec_ad": 15, "visa": 12}
DEV = ["screw", "hazelnut", "metal_nut", "capsule", "pill", "toothbrush", "zipper", "cable", "bottle", "leather"]
SEEDS = [0, 1, 2, 3, 4]
TOL = 0.5e-4 + 1e-9   # benchmark_results.csv is written with float_format="%.4f"


def run_dir(ds, m, s):
    d = glob.glob(ROOTS[(ds, m)].format(s=s) + "/*/")
    assert len(d) == 1, f"expected one run folder for {ds} {m} seed {s}, found {len(d)}"
    return d[0]


def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(ds):
    bench, data = {}, {}
    for m in ("pca", "nn"):
        for s in SEEDS:
            b = pd.read_csv(os.path.join(run_dir(ds, m, s), "benchmark_results.csv"))
            bench[(m, s)] = b[b.Category != "Average"].set_index("Category")
    cats = sorted(bench[("pca", 0)].index)
    assert len(cats) == N_CATS[ds], f"{ds}: {len(cats)} categories"
    for k, b in bench.items():
        assert sorted(b.index) == cats, f"{ds} {k}: category set differs"
    # full-precision image metrics recomputed from the per-image scores; pixel metrics only exist rounded (4 decimals)
    exact = {k: b.copy() for k, b in bench.items()}
    for c in cats:
        ref, S = None, {"pca": [], "nn": []}
        for m in ("pca", "nn"):
            for s in SEEDS:
                f = pd.read_csv(os.path.join(run_dir(ds, m, s), f"scores_{c}.csv")).sort_values("path").reset_index(drop=True)
                if ref is None:
                    ref = f[["path", "label"]]
                assert f.path.equals(ref.path) and f.label.equals(ref.label), f"{ds} {c} {m} seed {s}: images/labels differ"
                y = ref.label.values.astype(int)
                # the recomputed metrics must equal main.py's own numbers, which it stores rounded to 4 decimals
                for col, val in (("Image AUROC", roc_auc_score(y, f.score)), ("Image AUPR", average_precision_score(y, f.score))):
                    stored = bench[(m, s)].loc[c, col]
                    assert abs(val - stored) <= TOL, f"{col} mismatch {ds} {c} {m} seed {s}: recomputed {val:.6f}, stored {stored:.4f}"
                    exact[(m, s)].loc[c, col] = val
                S[m].append(f.score.values)
        data[c] = dict(y=ref.label.values.astype(int), pca=np.array(S["pca"]), nn=np.array(S["nn"]))
    return cats, exact, data


def subsets(ds, cats):
    if ds == "mvtec_ad":
        return {"MVTec, all 15": cats, "MVTec, 10 development": [c for c in cats if c in DEV],
                "MVTec, 5 unseen": [c for c in cats if c not in DEV]}
    return {"VisA, all 12 (unseen)": cats}


def verdict(lo, hi):
    return "comparable" if lo <= 0 <= hi else ("NN higher" if lo > 0 else "NN lower")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--out", default="B_analysis")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); rng = np.random.default_rng(0)
    pd.set_option("display.width", 200)
    summary, boot_rows, pix_rows, cat_rows = [], [], [], []
    for ds in ("mvtec_ad", "visa"):
        cats, bench, data = load(ds)
        print(f"{ds}: {len(cats)} categories x {len(SEEDS)} seeds loaded; recomputed I-AUROC/I-AUPR equal main.py's (within its 4-decimal rounding)")
        subs = subsets(ds, cats)
        # point estimates: per seed, mean over the subset's categories; then mean and SD over seeds
        for name, cs in subs.items():
            for metric in ("Image AUROC", "Image AUPR", "Pixel AUROC", "AU-PRO"):
                v = {m: np.array([bench[(m, s)].loc[cs, metric].mean() * 100 for s in SEEDS]) for m in ("pca", "nn")}
                summary.append(dict(subset=name, metric=metric, SubspaceAD=v["pca"].mean(), SubspaceAD_sd=v["pca"].std(ddof=1),
                                    NN=v["nn"].mean(), NN_sd=v["nn"].std(ddof=1)))
                if metric in ("Pixel AUROC", "AU-PRO"):
                    d = v["nn"] - v["pca"]
                    pix_rows.append(dict(subset=name, metric=metric, mean_diff=d.mean(), min_seed=d.min(), max_seed=d.max(),
                                         seeds_NN_higher=int((d > 0).sum())))
        for c in cats:
            cat_rows.append(dict(dataset=ds, category=c, split=("development" if ds == "mvtec_ad" and c in DEV else "unseen"),
                                 SubspaceAD=np.mean([bench[("pca", s)].loc[c, "Image AUROC"] for s in SEEDS]) * 100,
                                 NN=np.mean([bench[("nn", s)].loc[c, "Image AUROC"] for s in SEEDS]) * 100))
        # paired bootstrap, image level
        reps = {(n, mt): [] for n in subs for mt in ("I-AUROC", "I-AUPR")}
        for t in range(args.n_boot):
            ss = rng.choice(len(SEEDS), len(SEEDS), replace=True)
            dA, dP = {}, {}
            for c in cats:
                y = data[c]["y"]; pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
                ii = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); yy = y[ii]
                dA[c] = np.mean([fast_auc(yy, data[c]["nn"][s][ii]) - fast_auc(yy, data[c]["pca"][s][ii]) for s in ss]) * 100
                dP[c] = np.mean([average_precision_score(yy, data[c]["nn"][s][ii]) - average_precision_score(yy, data[c]["pca"][s][ii]) for s in ss]) * 100
            for n, cs in subs.items():
                reps[(n, "I-AUROC")].append(np.mean([dA[c] for c in cs])); reps[(n, "I-AUPR")].append(np.mean([dP[c] for c in cs]))
            if (t + 1) % 500 == 0:
                print(f"  {ds}: {t + 1}/{args.n_boot} bootstrap replicates", flush=True)
        for n, cs in subs.items():
            for mt, col in (("I-AUROC", "Image AUROC"), ("I-AUPR", "Image AUPR")):
                x = np.array(reps[(n, mt)]); lo, hi = np.percentile(x, [2.5, 97.5])
                point = np.mean([(bench[("nn", s)].loc[cs, col].mean() - bench[("pca", s)].loc[cs, col].mean()) * 100 for s in SEEDS])
                boot_rows.append(dict(subset=n, metric=mt, NN_minus_SubspaceAD=point, lo=lo, hi=hi, verdict=verdict(lo, hi)))
    summ = pd.DataFrame(summary); boot = pd.DataFrame(boot_rows); pix = pd.DataFrame(pix_rows); cat = pd.DataFrame(cat_rows)
    cat["diff"] = cat.NN - cat.SubspaceAD
    for df, f in ((summ, "summary"), (boot, "image_bootstrap"), (pix, "pixel_per_seed"), (cat, "per_category")):
        df.to_csv(f"{args.out}/{f}.csv", index=False)
    print("\n== Mean over 5 seeds (SD over seeds), percent ==")
    print(summ.round(2).to_string(index=False))
    print("\n== Image level: NN - SubspaceAD, paired bootstrap 95% interval (points) ==")
    print(boot.round(2).to_string(index=False))
    print("\n== Pixel level: NN - SubspaceAD per seed (no maps saved, so no image bootstrap) ==")
    print(pix.round(2).to_string(index=False))
    print("\n== I-AUROC per category, mean over seeds ==")
    print(cat.round(1).to_string(index=False))
    print("\n== Cost ==")
    for ds in ("mvtec_ad", "visa"):
        logs = [open(os.path.join(run_dir(ds, "nn", s), "run.log")).read() for s in SEEDS]
        bank = [int(x) for t in logs for x in re.findall(r"NN memory bank: (\d+) patches", t)]
        plog = [open(os.path.join(run_dir(ds, "pca", s), "run.log")).read() for s in SEEDS]
        ks = [int(x) for t in plog for x in re.findall(r"selected k=(\d+)", t)]
        print(f"{ds}: NN bank patches per category mean {np.mean(bank):.0f} (n={len(bank)}) -> {np.mean(bank) * 1536 / 1e6:.1f} M floats | "
              + (f"PCA k mean {np.mean(ks):.0f} (n={len(ks)}) -> {(np.mean(ks) + 1) * 1536 / 1e6:.2f} M floats" if ks else "PCA k not in run.log"))
    print(f"\nResults saved in {args.out}")


if __name__ == "__main__":
    main()

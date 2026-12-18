"""
Protocol F analysis (frozen 16 December 2026, 20:19). CPU only.

Reads rtF/<dataset>_seed<s>/rtF_<category>.npz (raw per-patch scores of 10 variants) and reports:
  Q1  N120g - N30g (and N30g - N0) in I-AUROC: on the categories where NN lost in Experiment B, and per dataset
  Q2  for every non-baseline variant: lower 2.5 % bootstrap bound of mean I-AUROC (V - N0) over MVTec AD and of
      (V - S0) over VisA; resolves the trade-off iff both bounds >= -0.5 points
  Q3  absorption (descriptive): defect-patch detection share above each variant's own normal 99th percentile (all
      variants), and, for the nine variants on L2-normalised features only, the mean score reduction relative to N0
      on normal and on defect patches, in units of N0's normal 99th percentile (S0 lives on another scale)
  Pixel P-AUROC and AU-PRO on 168 x 168 maps (paired, comparable across variants, not the official full-resolution
  numbers), with a paired bootstrap of (V - S0); I-AUPR point estimates.
Bootstrap: 2000 replicates; seeds resampled; within each category, test images resampled stratified by label, the same
images for every variant and seed.
"""
import argparse, glob, json, os
import numpy as np, pandas as pd, cv2
from scipy.ndimage import label as cc_label
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

LOSERS = [("visa", "macaroni1"), ("visa", "macaroni2"), ("visa", "fryum"), ("visa", "capsules"), ("mvtec_ad", "screw")]
MARGIN = -0.5
NORMALISED = ["N0", "N30g", "N120g", "P5", "R2", "R5", "R10", "R20", "R50"]
CANDIDATES = ["N30g", "N120g", "P5", "R2", "R5", "R10", "R20", "R50"]
N_BINS, N_THR, FPR_LIMIT = 512, 200, 0.3


def post_process(m48, res=672):
    return cv2.GaussianBlur(cv2.resize(m48.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR), (3, 3), 4.0)

def topk_mean(arr, frac=0.01):
    flat = arr.ravel(); k = max(1, int(len(flat) * frac))
    return float(np.mean(flat[np.argpartition(flat, -k)[-k:]]))

def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pixel_summaries(maps, gt):
    """Exact P-AUROC and AU-PRO, plus per-image sufficient statistics for the bootstrap.
    maps, gt: (n, 168, 168). P-AUROC bootstrap uses N_BINS quantile bins; AU-PRO uses the exact thresholds of the
    full-sample computation (N_THR negative-pixel quantiles), so the unweighted bootstrap statistic equals the exact AU-PRO."""
    n = len(maps); flat = maps.reshape(n, -1); g = gt.reshape(n, -1)
    p_auroc = roc_auc_score(g.ravel(), flat.ravel()) if 0 < g.sum() < g.size else np.nan
    sample = flat.ravel()[np.random.default_rng(0).choice(flat.size, min(flat.size, 500000), replace=False)]
    edges = np.unique(np.quantile(sample, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    b = np.searchsorted(edges, flat, side="right")
    nb = len(edges) + 1
    pos = np.stack([np.bincount(b[i][g[i]], minlength=nb) for i in range(n)]).astype(np.uint16)
    neg = np.stack([np.bincount(b[i][~g[i]], minlength=nb) for i in range(n)]).astype(np.uint16)
    neg_all = np.sort(flat[~g])
    thr = np.quantile(neg_all, np.linspace(1.0, 1.0 - FPR_LIMIT, N_THR))
    neg_above = np.stack([(~g[i]).sum() - np.searchsorted(np.sort(flat[i][~g[i]]), thr, side="right") for i in range(n)]).astype(np.uint16)
    neg_count = (~g).sum(1)
    reg_img, reg_frac = [], []
    for i in range(n):
        if g[i].any():
            lab, k = cc_label(gt[i])
            for r in range(1, k + 1):
                v = np.sort(maps[i][lab == r])
                reg_img.append(i); reg_frac.append(1.0 - np.searchsorted(v, thr, side="right") / v.size)
    reg_img = np.array(reg_img, dtype=int); reg_frac = np.array(reg_frac).reshape(-1, N_THR)
    stats = dict(pos=pos.astype(np.float32), neg=neg.astype(np.float32), neg_above=neg_above.astype(np.float64),
                 neg_count=neg_count.astype(np.float64), reg_img=reg_img, reg_frac=reg_frac)
    return p_auroc, aupro_from(stats, np.ones(n)), stats


def auroc_from_hist(pos, neg):
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return np.nan
    below = np.concatenate([[0], np.cumsum(neg)[:-1]])
    return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def aupro_from(st, w):
    """AU-PRO up to FPR 0.3 for image weights w (bootstrap counts); same integration as analyze_rt2.aupro."""
    if len(st["reg_img"]) == 0:
        return np.nan
    fpr = (w @ st["neg_above"]) / (w @ st["neg_count"])
    rw = w[st["reg_img"]]
    if rw.sum() == 0:
        return np.nan
    pro = (rw @ st["reg_frac"]) / rw.sum()
    o = np.argsort(fpr, kind="stable"); fpr, pro = fpr[o], pro[o]
    fpr = np.concatenate([[0.0], fpr, [FPR_LIMIT]]); pro = np.concatenate([[pro[0]], pro, [pro[-1]]])
    keep = fpr <= FPR_LIMIT + 1e-12
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(pro[keep], fpr[keep]) / FPR_LIMIT)


def process_file(job):
    ds, s, f = job
    cat = os.path.basename(f)[len("rtF_"):-len(".npz")]
    d = np.load(f); R, cols, grid = d["R"], list(d["col_names"]), tuple(d["grid"])
    labels = d["labels"].astype(int); masks168 = d["masks168"] >= 0.5; m48 = d["masks48"].reshape(len(R), -1) >= 0.5
    img, pix, point = {}, {}, {}
    for j, c in enumerate(cols):
        sc, mm = [], []
        for i in range(len(R)):
            pm = post_process(R[i, :, j].reshape(grid)); sc.append(topk_mean(pm))
            mm.append(cv2.resize(pm, (168, 168), interpolation=cv2.INTER_AREA))
        sc = np.array(sc); img[c] = sc
        p_auroc, aupro, st = pixel_summaries(np.stack(mm), masks168)
        pix[c] = st
        point[c] = dict(i_auroc=roc_auc_score(labels, sc) * 100, i_aupr=average_precision_score(labels, sc) * 100,
                        p_auroc=p_auroc * 100, au_pro=aupro * 100,
                        p_auroc_binned=auroc_from_hist(st["pos"].sum(0), st["neg"].sum(0)) * 100)
    assert np.allclose(img["S0"], d["check_s0"], rtol=1e-4), f"S0 mismatch {ds} {cat} seed {s}"
    # absorption at patch level (raw scores, 48 x 48 grid)
    normal = R[labels == 0].reshape(-1, len(cols)); defect = R[m48]
    q = {c: np.quantile(normal[:, j], 0.99) for j, c in enumerate(cols)}
    absorb = {c: dict(D=float((defect[:, j] > q[c]).mean()) if len(defect) else np.nan) for j, c in enumerate(cols)}
    j0 = cols.index("N0")
    for c in NORMALISED:
        j = cols.index(c)
        absorb[c]["red_normal"] = float(np.mean(normal[:, j0] - normal[:, j]) / q["N0"])
        absorb[c]["red_defect"] = float(np.mean(defect[:, j0] - defect[:, j]) / q["N0"]) if len(defect) else np.nan
    return dict(ds=ds, seed=s, cat=cat, labels=labels, img=img, pix=pix, point=point, absorb=absorb, cols=cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="rtF"); ap.add_argument("--out", default="rtF_analysis")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); rng = np.random.default_rng(0)
    from multiprocessing import Pool
    jobs = [(ds, s, f) for ds in ("mvtec_ad", "visa") for s in args.seeds
            for f in sorted(glob.glob(f"{args.root}/{ds}_seed{s}/rtF_*.npz"))]
    expected = {"mvtec_ad": 15, "visa": 12}
    for ds, n in expected.items():
        for s in args.seeds:
            k = len(glob.glob(f"{args.root}/{ds}_seed{s}/rtF_*.npz"))
            assert k == n, f"{ds} seed {s}: {k} tables, expected {n}"
    res = {}
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(process_file, jobs):
            res[(r["ds"], r["seed"], r["cat"])] = r; print(f"  done: {r['ds']} seed {r['seed']} {r['cat']}", flush=True)
    cols = next(iter(res.values()))["cols"]
    cats = {ds: sorted({k[2] for k in res if k[0] == ds}) for ds in expected}
    seeds = args.seeds
    for ds in expected:   # same test images across seeds (paired design)
        for c in cats[ds]:
            for s in seeds[1:]:
                assert np.array_equal(res[(ds, s, c)]["labels"], res[(ds, seeds[0], c)]["labels"]), f"labels differ {ds} {c}"
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)

    # ---------- point estimates ----------
    rows = [dict(dataset=k[0], seed=k[1], category=k[2], variant=v, **r["point"][v]) for k, r in res.items() for v in cols]
    pts = pd.DataFrame(rows); pts.to_csv(f"{args.out}/per_category_seed.csv", index=False)
    binerr = float((pts.p_auroc - pts.p_auroc_binned).abs().max())
    per_seed = pts.groupby(["dataset", "variant", "seed"])[["i_auroc", "i_aupr", "p_auroc", "au_pro"]].mean().reset_index()
    summ = per_seed.groupby(["dataset", "variant"]).agg(i_auroc=("i_auroc", "mean"), i_sd=("i_auroc", "std"), i_aupr=("i_aupr", "mean"),
                                                         p_auroc=("p_auroc", "mean"), au_pro=("au_pro", "mean")).reset_index()
    summ["order"] = summ.variant.map(cols.index); summ = summ.sort_values(["dataset", "order"]).drop(columns="order")
    summ.to_csv(f"{args.out}/summary.csv", index=False)
    print("\n== Mean over categories and 5 seeds (%); pixel metrics on 168 x 168 maps ==")
    print(summ.round(2).to_string(index=False))
    print(f"(binned P-AUROC used for the pixel bootstrap differs from the exact value by at most {binerr:.3f} points)")

    # ---------- bootstrap ----------
    print(f"\n== Paired bootstrap, {args.n_boot} replicates ==", flush=True)
    img_contrasts = [("N120g", "N30g"), ("N30g", "N0")] + [(v, "N0") for v in CANDIDATES] + [(v, "S0") for v in CANDIDATES] + [("N0", "S0")]
    groups = {"MVTec AD (15)": [("mvtec_ad", c) for c in cats["mvtec_ad"]], "VisA (12)": [("visa", c) for c in cats["visa"]],
              "NN-loss categories (5)": LOSERS}
    for g in LOSERS:
        assert g[1] in cats[g[0]], f"missing loss category {g}"
    boot_img = {(a, b, gname): [] for a, b in img_contrasts for gname in groups}
    boot_pix = {(v, m, ds): [] for v in cols if v != "S0" for m in ("p_auroc", "au_pro") for ds in expected}
    allcats = [(ds, c) for ds in expected for c in cats[ds]]
    for t in range(args.n_boot):
        ss = rng.choice(seeds, len(seeds), replace=True)
        uniq, cnt = np.unique(ss, return_counts=True)
        per_cat = {}
        for ds, c in allcats:
            y = res[(ds, seeds[0], c)]["labels"]; pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            ii = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); yy = y[ii]
            w = np.bincount(ii, minlength=len(y)).astype(float)
            w32 = w.astype(np.float32)
            auc, pa, pr = {}, {}, {}
            for v in cols:   # each resampled seed computed once, weighted by how often it was drawn
                a_ = [fast_auc(yy, res[(ds, s, c)]["img"][v][ii]) for s in uniq]
                p_ = [auroc_from_hist(w32 @ res[(ds, s, c)]["pix"][v]["pos"], w32 @ res[(ds, s, c)]["pix"][v]["neg"]) for s in uniq]
                r_ = [aupro_from(res[(ds, s, c)]["pix"][v], w) for s in uniq]
                auc[v] = np.average(a_, weights=cnt) * 100; pa[v] = np.average(p_, weights=cnt) * 100; pr[v] = np.average(r_, weights=cnt) * 100
            per_cat[(ds, c)] = (auc, pa, pr)
        for a, b in img_contrasts:
            for gname, members in groups.items():
                boot_img[(a, b, gname)].append(np.mean([per_cat[m][0][a] - per_cat[m][0][b] for m in members]))
        for v in cols:
            if v == "S0":
                continue
            for ds in expected:
                members = [(ds, c) for c in cats[ds]]
                boot_pix[(v, "p_auroc", ds)].append(np.nanmean([per_cat[m][1][v] - per_cat[m][1]["S0"] for m in members]))
                boot_pix[(v, "au_pro", ds)].append(np.nanmean([per_cat[m][2][v] - per_cat[m][2]["S0"] for m in members]))
        if (t + 1) % 200 == 0:
            print(f"  {t + 1}/{args.n_boot} replicates", flush=True)

    def point_diff(a, b, members):
        return float(np.mean([np.mean([res[(ds, s, c)]["point"][a]["i_auroc"] - res[(ds, s, c)]["point"][b]["i_auroc"] for s in seeds]) for ds, c in members]))

    brows = []
    for (a, b, gname), x in boot_img.items():
        x = np.array(x); lo, hi = np.percentile(x, [2.5, 97.5])
        brows.append(dict(contrast=f"{a} - {b}", group=gname, mean=point_diff(a, b, groups[gname]), lo=lo, hi=hi))
    bimg = pd.DataFrame(brows); bimg.to_csv(f"{args.out}/bootstrap_image.csv", index=False)

    # ---------- Q1 ----------
    print("\n== Q1: is NN's deficit a rotation-sampling problem? (I-AUROC points) ==")
    q1 = bimg[bimg.contrast.isin(["N120g - N30g", "N30g - N0"])]
    print(q1.round(2).to_string(index=False))
    q1l = q1[(q1.contrast == "N120g - N30g") & (q1.group == "NN-loss categories (5)")].iloc[0]
    print(f"  Decision: {'denser sampling helps on the NN-loss categories' if q1l.lo > 0 else 'denser sampling does not help on the NN-loss categories (interval includes 0 or lies below)'} "
          f"[{q1l.lo:+.2f}, {q1l.hi:+.2f}]")

    # ---------- Q2 ----------
    print("\n== Q2: does a published in-between scorer resolve the trade-off? (non-inferiority, margin 0.5) ==")
    q2 = []
    for v in CANDIDATES:
        m = bimg[(bimg.contrast == f"{v} - N0") & (bimg.group == "MVTec AD (15)")].iloc[0]
        vv = bimg[(bimg.contrast == f"{v} - S0") & (bimg.group == "VisA (12)")].iloc[0]
        q2.append(dict(variant=v, MVTec_vs_N0=m["mean"], MVTec_LCB=m.lo, VisA_vs_S0=vv["mean"], VisA_LCB=vv.lo,
                       resolves=bool(m.lo >= MARGIN and vv.lo >= MARGIN)))
    q2 = pd.DataFrame(q2); q2.to_csv(f"{args.out}/q2_decision.csv", index=False)
    print(q2.round(2).to_string(index=False))
    winners = list(q2[q2.resolves].variant)
    print("  Decision: " + (f"resolved by prior-work rule(s): {', '.join(winners)}" if winners else
                            "no tested configuration resolves the trade-off (evidence against these configurations, not proof of a gap)"))
    print("\n== Other image-level contrasts (I-AUROC points) ==")
    print(bimg[~bimg.contrast.isin(["N120g - N30g", "N30g - N0"])].round(2).to_string(index=False))

    # ---------- pixel ----------
    prow = []
    for (v, m, ds), x in boot_pix.items():
        x = np.array(x); lo, hi = np.percentile(x, [2.5, 97.5])
        pt = float(np.mean([np.mean([res[(ds, s, c)]["point"][v][m] - res[(ds, s, c)]["point"]["S0"][m] for s in seeds]) for c in cats[ds]]))
        prow.append(dict(variant=v, metric=m, dataset=ds, minus_S0=pt, lo=lo, hi=hi))
    ppix = pd.DataFrame(prow); ppix.to_csv(f"{args.out}/bootstrap_pixel.csv", index=False)
    print("\n== Pixel level, variant - S0 (points, 168 x 168 maps, paired bootstrap) ==")
    print(ppix.round(2).to_string(index=False))

    # ---------- Q3 ----------
    arows = []
    for ds in expected:
        for v in cols:
            vals = [res[(ds, s, c)]["absorb"][v] for s in seeds for c in cats[ds]]
            row = dict(dataset=ds, variant=v, defect_share_above_own_q99=np.nanmean([a["D"] for a in vals]))
            if v in NORMALISED:
                row["reduction_vs_N0_normal"] = np.nanmean([a["red_normal"] for a in vals])
                row["reduction_vs_N0_defect"] = np.nanmean([a["red_defect"] for a in vals])
            arows.append(row)
    ab = pd.DataFrame(arows); ab.to_csv(f"{args.out}/absorption.csv", index=False)
    print("\n== Q3 absorption (descriptive): defect-patch share above own normal 99th percentile; for normalised-feature variants,")
    print("   mean score reduction vs N0 on normal / defect patches in units of N0's normal 99th percentile ==")
    print(ab.round(3).to_string(index=False))

    # ---------- per category and cost ----------
    pc = pts.groupby(["dataset", "category", "variant"]).i_auroc.mean().unstack()[cols]
    pc.to_csv(f"{args.out}/per_category.csv")
    print("\n== I-AUROC per category, mean over seeds ==")
    print(pc.round(1).to_string())
    metas = [json.load(open(f)) for ds in expected for s in seeds for f in glob.glob(f"{args.root}/{ds}_seed{s}/rtF_*.json")]
    print("\n== Cost ==")
    bp = pd.DataFrame([m["bank_patches"] for m in metas]).mean()
    print("mean bank patches:", bp.round(0).to_dict(), "| S0 k mean:", round(np.mean([m["s0_k"] for m in metas])),
          "| scoring s/image (all variants):", round(np.mean([m["scoring_seconds_per_image_all_variants"] for m in metas]), 3))
    print(f"\nResults saved in {args.out}")


if __name__ == "__main__":
    main()

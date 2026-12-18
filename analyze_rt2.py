"""
Analysis of step 2 (frozen protocol, 14 December 16:43). CPU only, no PyTorch.

Reads rt2/main_seed*/rt2_<cat>.npz and computes, for all 20 variants:
  - I-AUROC (SubspaceAD post-processing + top-1 % image score), AU-PRO on 168 x 168 maps
  - family A / family B patch detection D(M): share of defect patches above the 99th percentile of the
    normal patches of the same category and seed, per defect type, averaged over seeds, then over the
    family's defect types (equal weights)
  - recovery R_j = (D(M_j) - D(base)) / (D(M5) - D(base)), with base M1 at the same rank level
  - paired bootstrap (seeds and test images, stratified by label; thresholds recomputed in every replicate)
  - the frozen decision table
"""
import argparse, glob, json, os
import numpy as np, pandas as pd, cv2
from scipy.ndimage import label as cc_label
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

FAMILY_A = [("toothbrush", "defective"), ("zipper", "squeezed_teeth"), ("capsule", "squeeze"),
            ("pill", "scratch"), ("hazelnut", "crack"), ("hazelnut", "hole")]
FAMILY_B = [("cable", "missing_cable"), ("metal_nut", "flip"), ("metal_nut", "color"),
            ("cable", "missing_wire"), ("pill", "pill_type")]
Q = 0.99
DENOM_MIN = 0.02          # denominator below 2 pp (or not positive): inconclusive
B_LIMIT = 0.02            # family-B loss allowed: 2 pp
MECH = [  # (variant, base, label)
    ("M2_hi_pp", "M1_hi", "centering, per patch, high rank"), ("M2_hi_pi", "M1_hi", "centering, per image, high rank"),
    ("M3_hi", "M1_hi", "covariance construction, high rank"),
    ("M4_hi_pp", "M1_hi", "both, per patch, high rank"), ("M4_hi_pi", "M1_hi", "both, per image, high rank"),
    ("M2_lo_pp", "M1_lo", "centering, per patch, low rank"), ("M2_lo_pi", "M1_lo", "centering, per image, low rank"),
    ("M3_lo", "M1_lo", "covariance construction, low rank"),
    ("M4_lo_pp", "M1_lo", "both, per patch, low rank"), ("M4_lo_pi", "M1_lo", "both, per image, low rank"),
    ("M1_lo", "M1_hi", "rank (low vs high)"),
]
BOOT_VARIANTS = sorted({v for v, b, _ in MECH} | {b for v, b, _ in MECH} | {"M5"})


# ---------- SubspaceAD post-processing, image score, metrics ----------
def post_process(m48, res=672):
    return cv2.GaussianBlur(cv2.resize(m48.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR), (3, 3), 4.0)

def topk_mean(arr, frac=0.01):
    flat = arr.ravel(); k = max(1, int(len(flat) * frac))
    return float(np.mean(flat[np.argpartition(flat, -k)[-k:]]))

def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def aupro(maps168, masks168, fpr_limit=0.3, n_thr=200):
    gt = masks168 >= 0.5; scores = maps168.astype(np.float64); neg = scores[~gt]
    regions = []
    for i in range(len(gt)):
        if gt[i].any():
            lab, n = cc_label(gt[i])
            regions += [np.sort(scores[i][lab == r]) for r in range(1, n + 1)]
    if not regions or neg.size == 0:
        return np.nan
    thr = np.quantile(neg, np.linspace(1.0, 1.0 - fpr_limit, n_thr)); neg_sorted = np.sort(neg)
    fpr = 1.0 - np.searchsorted(neg_sorted, thr, side="right") / neg.size
    pro = np.mean([1.0 - np.searchsorted(r, thr, side="right") / r.size for r in regions], axis=0)
    o = np.argsort(fpr); fpr, pro = fpr[o], pro[o]
    fpr = np.concatenate([[0.0], fpr, [fpr_limit]]); pro = np.concatenate([[pro[0]], pro, [pro[-1]]])
    keep = fpr <= fpr_limit + 1e-12
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(pro[keep], fpr[keep]) / fpr_limit)

def weighted_quantile(sorted_vals, elem_weights, q=Q):
    """Exactly np.quantile(x, q) (linear interpolation) of the multiset in which sorted_vals[i] occurs
    elem_weights[i] times (integer weights, sorted_vals ascending)."""
    cw = np.cumsum(elem_weights); M = cw[-1]
    h = (M - 1) * q; lo = int(np.floor(h)); hi = int(np.ceil(h))
    vlo = sorted_vals[np.searchsorted(cw, lo, side="right")]
    vhi = sorted_vals[np.searchsorted(cw, hi, side="right")]
    return vlo + (h - lo) * (vhi - vlo)


# ---------- per-file work ----------
def process_file(job):
    s, f = job
    cat = os.path.basename(f)[4:-4]; d = np.load(f)
    R, cols, grid = d["R"], list(d["col_names"]), tuple(d["grid"])
    labels, defects, masks168 = d["labels"], d["defects"], d["masks168"]
    m48 = d["masks48"].reshape(len(R), -1) >= 0.5
    img, cat_rows = {}, []
    for j, c in enumerate(cols):
        sc, mm = [], []
        for i in range(len(R)):
            pm = post_process(R[i, :, j].reshape(grid)); sc.append(topk_mean(pm))
            mm.append(cv2.resize(pm, (168, 168), interpolation=cv2.INTER_AREA))
        sc = np.array(sc); img[c] = sc
        cat_rows.append(dict(seed=s, category=cat, variant=c, i_auroc=roc_auc_score(labels, sc) * 100,
                             au_pro=aupro(np.stack(mm), masks168) * 100))
    assert np.allclose(img["B0"], d["check_b0"], rtol=1e-4), f"B0 mismatch {cat} seed {s}"
    # patch data for the families (raw residuals, as in step 1)
    fam_types = [dt for c_, dt in FAMILY_A + FAMILY_B if c_ == cat]
    patch = {}
    if fam_types:
        norm_idx = np.where(labels == 0)[0]
        for j, c in enumerate(cols):
            nv = R[norm_idx, :, j]                                         # (n_norm, P)
            order = np.argsort(nv.ravel(), kind="stable")
            entry = dict(norm_sorted=nv.ravel()[order], norm_img=np.repeat(np.arange(len(norm_idx)), nv.shape[1])[order],
                         norm_idx=norm_idx, types={})
            for dt in fam_types:
                ii = np.where(defects == dt)[0]
                entry["types"][dt] = dict(idx=ii, vals=[np.sort(R[i, m48[i], j]) for i in ii])
            patch[c] = entry
    return dict(seed=s, category=cat, labels=labels, img=img, cat_rows=cat_rows, patch=patch)


def share_for(entry, dt, thr, w_def=None):
    """Share of defect patches above thr for defect type dt; w_def = per-image resampling counts (or None)."""
    vals = entry["types"][dt]["vals"]
    if w_def is None:
        w_def = np.ones(len(vals), dtype=int)
    above = np.array([v.size - np.searchsorted(v, thr, side="right") for v in vals])
    sizes = np.array([v.size for v in vals])
    tot = (w_def * sizes).sum()
    return np.nan if tot == 0 else (w_def * above).sum() / tot


def family_D(results, family, variants, seed_list, img_sample=None):
    """D(M) for each variant: per defect type the mean over seeds (seed_list may repeat) of the share,
    then the mean over the family's types. img_sample[cat] = resampled image indices (or None = all)."""
    out = {}
    for v in variants:
        per_type = []
        for cat, dt in family:
            vals = []
            for s in seed_list:
                e = results[(s, cat)]["patch"][v]
                if img_sample is None:
                    thr = np.quantile(e["norm_sorted"], Q)
                    sh = share_for(e, dt, thr)
                else:
                    ii = img_sample[cat]; n = len(results[(s, cat)]["labels"])
                    cnt = np.bincount(ii, minlength=n)
                    thr = weighted_quantile(e["norm_sorted"], cnt[e["norm_idx"]][e["norm_img"]])
                    sh = share_for(e, dt, thr, cnt[e["types"][dt]["idx"]])
                vals.append(sh)
            per_type.append(np.nanmean(vals) if np.any(~np.isnan(vals)) else np.nan)
        out[v] = float(np.nanmean(per_type))
    return out


def stratified_sample(labels, rng):
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="rt2"); ap.add_argument("--out", default="rt2_analysis")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); rng = np.random.default_rng(0)
    from multiprocessing import Pool
    jobs = [(s, f) for s in args.seeds for f in sorted(glob.glob(f"{args.root}/main_seed{s}/rt2_*.npz"))]
    assert jobs, "no step-2 tables found"
    results = {}
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(process_file, jobs):
            results[(r["seed"], r["category"])] = r; print(f"  done: seed {r['seed']} {r['category']}", flush=True)
    seeds = sorted({k[0] for k in results}); cats = sorted({k[1] for k in results})
    variants = list(results[(seeds[0], cats[0])]["img"].keys())
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)

    # ---------- image level ----------
    cat_df = pd.DataFrame([row for r in results.values() for row in r["cat_rows"]])
    cat_df.to_csv(f"{args.out}/per_category_seed.csv", index=False)
    per_seed = cat_df.groupby(["variant", "seed"])[["i_auroc", "au_pro"]].mean().reset_index()
    summ = per_seed.groupby("variant").agg(i_auroc=("i_auroc", "mean"), i_sd=("i_auroc", "std"), au_pro=("au_pro", "mean")).reindex(variants)

    # ---------- family point estimates ----------
    DA = family_D(results, FAMILY_A, variants, seeds); DB = family_D(results, FAMILY_B, variants, seeds)
    summ["D_A"] = pd.Series(DA); summ["D_B"] = pd.Series(DB)
    print("\n== All variants: mean over the 10 categories and 5 seeds; D_A / D_B = family detection shares ==")
    print(summ.round(3).to_string()); summ.to_csv(f"{args.out}/summary.csv")
    pc = cat_df.groupby(["category", "variant"]).i_auroc.mean().unstack()[variants]
    pc.to_csv(f"{args.out}/per_category.csv")
    print("\n== I-AUROC per category (selected variants) ==")
    print(pc[["B0", "M1_hi", "M2_hi_pp", "M3_hi", "M4_hi_pp", "M5", "R24", "K24", "K128", "NN"]].round(1).to_string())

    # ---------- bootstrap ----------
    print(f"\n== Paired bootstrap, {args.n_boot} replicates (seeds and images resampled; thresholds recomputed) ==", flush=True)
    img_pairs = [("M5", "R24"), ("M5", "K24"), ("M5", "K128"), ("NN", "M5"), ("B0", "M1_hi"),
                 ("M2_hi_pp", "M1_hi"), ("M3_hi", "M1_hi"), ("M4_hi_pp", "M1_hi")]
    fam_cats = sorted({c for c, _ in FAMILY_A + FAMILY_B})
    bootA = {v: [] for v in BOOT_VARIANTS}; bootB = {v: [] for v in BOOT_VARIANTS}; boot_img = {p: [] for p in img_pairs}
    labels_of = {c: results[(seeds[0], c)]["labels"] for c in cats}
    for t in range(args.n_boot):
        ss = list(rng.choice(seeds, len(seeds), replace=True))
        samp = {c: stratified_sample(labels_of[c], rng) for c in cats}
        a = family_D(results, FAMILY_A, BOOT_VARIANTS, ss, {c: samp[c] for c in fam_cats})
        b = family_D(results, FAMILY_B, BOOT_VARIANTS, ss, {c: samp[c] for c in fam_cats})
        for v in BOOT_VARIANTS:
            bootA[v].append(a[v]); bootB[v].append(b[v])
        for p in img_pairs:
            diffs = []
            for c in cats:
                ii = samp[c]; y = labels_of[c][ii]
                diffs.append(np.mean([fast_auc(y, results[(s, c)]["img"][p[0]][ii]) - fast_auc(y, results[(s, c)]["img"][p[1]][ii]) for s in ss]))
            boot_img[p].append(np.mean(diffs) * 100)
        if (t + 1) % 200 == 0:
            print(f"  {t + 1}/{args.n_boot} replicates", flush=True)
    bootA = {v: np.array(x) for v, x in bootA.items()}; bootB = {v: np.array(x) for v, x in bootB.items()}
    ci = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))

    rows = []
    for p in img_pairs:
        x = np.array(boot_img[p]); lo, hi = ci(x)
        rows.append(dict(contrast=f"{p[0]} - {p[1]}", mean=float(np.nanmean(x)), lo=lo, hi=hi))
    img_ci = pd.DataFrame(rows).set_index("contrast"); img_ci.to_csv(f"{args.out}/bootstrap_image_level.csv")
    print("\nImage level, mean I-AUROC difference (points):"); print(img_ci.round(2).to_string())

    # ---------- mechanism table ----------
    mrows = []
    for v, base, lab in MECH:
        den = DA["M5"] - DA[base]; num = DA[v] - DA[base]
        R = num / den if den > 0 else np.nan
        loA, hiA = ci(bootA[v] - bootA[base]); b_loss = DB[base] - DB[v]; loB, hiB = ci(bootB[base] - bootB[v])
        if den < DENOM_MIN:
            verdict = "inconclusive (denominator < 2 pp)"
        elif R >= 0.5 and loA > 0 and b_loss <= B_LIMIT:
            verdict = "EXPLAINS family A"
        elif R >= 0.5 and loA > 0:
            verdict = "trade-off (family B loss > 2 pp)"
        else:
            verdict = "does not explain"
        mrows.append(dict(contrast=lab, variant=v, base=base, D_A_variant=DA[v], D_A_base=DA[base], D_A_M5=DA["M5"],
                          R=R, dA_lo=loA, dA_hi=hiA, B_loss=b_loss, B_loss_lo=loB, B_loss_hi=hiB, verdict=verdict))
    mech = pd.DataFrame(mrows); mech.to_csv(f"{args.out}/mechanism.csv", index=False)
    print("\n== Mechanism contrasts (family A recovery R, interval of D_A(variant) - D_A(base), family-B loss) ==")
    print(mech.round(3).to_string(index=False))

    # ---------- per defect type detail ----------
    det = []
    for fam, members in (("A", FAMILY_A), ("B", FAMILY_B)):
        for cat, dt in members:
            dd = family_D(results, [(cat, dt)], variants, seeds)
            det.append(dict(family=fam, category=cat, defect=dt, **dd))
    det = pd.DataFrame(det); det.to_csv(f"{args.out}/family_detail.csv", index=False)
    print("\n== Detection share per family defect type ==")
    print(det[["family", "category", "defect", "B0", "M1_hi", "M2_hi_pp", "M3_hi", "M4_hi_pp", "M1_lo", "M5", "K24", "K128", "NN"]].round(3).to_string(index=False))

    # ---------- capacity and cost ----------
    metas = [json.load(open(f)) for s in seeds for f in glob.glob(f"{args.root}/main_seed{s}/rt2_*.json")]
    comp = pd.DataFrame([m["total_components"] for m in metas]).mean()
    floats = pd.DataFrame([m["stored_floats"] for m in metas]).mean()
    sec = pd.DataFrame([m["scoring_seconds_per_image"] for m in metas]).mean()
    rk = pd.DataFrame([{k: m["ranks"][k] for k in ("k_high", "k_low", "m5_hi_capped", "between_rank")} for m in metas])
    print("\n== Capacity and cost (mean over categories and seeds) ==")
    print(pd.DataFrame({"total_components": comp, "stored_floats": floats}).round(0).to_string())
    print("scoring seconds per image:", sec.round(4).to_dict())
    print("ranks: k_high mean", round(rk.k_high.mean()), "| k_low mean", round(rk.k_low.mean()),
          "| M5_hi capped (total)", int(rk.m5_hi_capped.sum()), "| between rank min/max", rk.between_rank.min(), rk.between_rank.max())

    # ---------- decision table ----------
    print("\n== Decision table (frozen protocol) ==")
    expl = mech[mech.verdict == "EXPLAINS family A"]
    def says(prefix):
        hit = expl[expl.contrast.str.startswith(prefix)]
        return "YES: " + "; ".join(hit.contrast) if len(hit) else "no"
    print(f"  Centering (M2) explains family A:               {says('centering')}")
    print(f"  Covariance construction (M3) explains family A: {says('covariance')}")
    print(f"  Rank explains family A:                         {says('rank')}")
    k24, k128, nn = img_ci.loc["M5 - K24"], img_ci.loc["M5 - K128"], img_ci.loc["NN - M5"]
    rej = (k24.lo <= 0) or (k128.lo <= 0)
    print(f"  M5 not better than K24 or K128 -> reject V2 as a method: {'YES' if rej else 'no'} "
          f"(M5-K24 {k24['mean']:+.2f} [{k24.lo:+.2f}, {k24.hi:+.2f}]; M5-K128 {k128['mean']:+.2f} [{k128.lo:+.2f}, {k128.hi:+.2f}])")
    print(f"  NN not worse than M5 -> question whether PCA is needed: {'YES' if nn.hi >= 0 else 'no'} "
          f"(NN-M5 {nn['mean']:+.2f} [{nn.lo:+.2f}, {nn.hi:+.2f}])")
    tradeoffs = mech[mech.verdict.str.startswith("trade-off")]
    if len(tradeoffs):
        print("  Trade-offs (family A recovered but family B loss > 2 pp): " + "; ".join(tradeoffs.contrast))
    print(f"\nResults saved in {args.out}")


if __name__ == "__main__":
    main()

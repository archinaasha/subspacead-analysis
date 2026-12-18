"""
Protocol G (frozen 17 December 2026, 03:13): why patch-level gains do not reach image-level detection.
Diagnostic only, on the saved Protocol F tables (rtF/<dataset>_seed<s>/rtF_<category>.npz). CPU.

Scorers S0, N0, R10, R50. Contrasts N0->R50 (primary), N0->R10, N0->S0, R50->S0.
D1 pair decomposition (I-AUROC weighting, ties 1/2, exact margin split into anomalous-fell / normal-rose)
D2 top-1 % localisation on the 672 x 672 map (precision, coverage; normal images: border share, IoU with N0)
D3 pooled vs per-image defect-patch detection share (48 x 48 raw scores, own normal 99th percentile)
D4 per-image AUROC change by frozen defect-size bins, with each bin's exact contribution to the I-AUROC change
D5 aggregation sensitivity (max, top 0.1 %, top 1 %, top 5 %, top 10 %, mean) - diagnostic only
"""
import argparse, glob, os
import numpy as np, pandas as pd, cv2
from scipy.stats import rankdata

SCORERS = ["S0", "N0", "R10", "R50"]
CONTRASTS = [("N0", "R50"), ("N0", "R10"), ("N0", "S0"), ("R50", "S0")]
BIN_EDGES = [0.0, 0.001, 0.005, 0.01, 0.05, 1.0 + 1e-9]
BIN_NAMES = ["<0.1%", "0.1-0.5%", "0.5-1%", "1-5%", ">=5%"]
AGGS = {"max": None, "top0.1%": 0.001, "top1% (official)": 0.01, "top5%": 0.05, "top10%": 0.10, "mean": 1.0}
RES = 672
BORDER = int(round(0.05 * RES))


def post_process(m, res=RES):
    return cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR), (3, 3), 4.0)


def topk_mean(flat, frac):
    k = max(1, int(len(flat) * frac))
    return float(np.mean(flat[np.argpartition(flat, -k)[-k:]]))


def size_bin(area):
    return int(np.searchsorted(BIN_EDGES, area, side="right") - 1)


def process_file(job):
    ds, seed, f = job
    cat = os.path.basename(f)[len("rtF_"):-len(".npz")]
    d = np.load(f); R, cols, grid = d["R"], list(d["col_names"]), tuple(d["grid"])
    labels = d["labels"].astype(int); n = len(labels)
    m168 = d["masks168"] >= 0.5; m48 = d["masks48"].reshape(n, -1) >= 0.5
    area = m168.reshape(n, -1).mean(1)
    border = np.zeros((RES, RES), bool); border[:BORDER] = border[-BORDER:] = True; border[:, :BORDER] = border[:, -BORDER:] = True
    border = border.ravel()
    k1 = max(1, int(RES * RES * 0.01))
    out = dict(ds=ds, seed=seed, cat=cat, labels=labels, area=area, agg={}, prec={}, cov={}, border={}, iou={}, D={}, pooled={})
    top_sets = {}
    n_tie_boundary = 0
    for sc in SCORERS:
        j = cols.index(sc)
        agg = {a: np.zeros(n) for a in AGGS}
        prec, cov, bord = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        sets = []
        for i in range(n):
            flat = post_process(R[i, :, j].reshape(grid)).ravel()
            for a, fr in AGGS.items():
                agg[a][i] = float(flat.max()) if fr is None else (float(flat.mean()) if fr == 1.0 else topk_mean(flat, fr))
            order = np.argsort(-flat, kind="stable")             # deterministic: ties at the boundary go to the lowest pixel index
            top = order[:k1]
            n_tie_boundary += int(flat[order[k1 - 1]] == flat[order[k1]])
            sets.append(top)
            if labels[i] == 1 and m168[i].any():
                mk = cv2.resize(m168[i].astype(np.uint8), (RES, RES), interpolation=cv2.INTER_NEAREST).ravel().astype(bool)
                hit = mk[top].sum()
                prec[i], cov[i] = hit / k1, hit / mk.sum()
            if labels[i] == 0:
                bord[i] = border[top].mean()
        out["agg"][sc], out["prec"][sc], out["cov"][sc], out["border"][sc] = agg, prec, cov, bord
        top_sets[sc] = sets
        # D3: own normal 99th percentile on raw 48 x 48 scores
        q = np.quantile(R[labels == 0][:, :, j].ravel(), 0.99)
        per_img = np.array([(R[i, m48[i], j] > q).mean() if (labels[i] == 1 and m48[i].any()) else np.nan for i in range(n)])
        out["D"][sc] = per_img
        out["pooled"][sc] = (int(sum((R[i, m48[i], j] > q).sum() for i in range(n) if labels[i] == 1)),
                             int(sum(m48[i].sum() for i in range(n) if labels[i] == 1)))
    for sc in SCORERS:
        out["iou"][sc] = np.array([len(np.intersect1d(top_sets[sc][i], top_sets["N0"][i], assume_unique=True)) /
                                   len(np.union1d(top_sets[sc][i], top_sets["N0"][i])) if labels[i] == 0 else np.nan for i in range(n)])
    out["tie_boundary"] = n_tie_boundary
    out["no_defect_patch"] = np.array([labels[i] == 1 and not m48[i].any() for i in range(n)])
    return out


def pair_state(sa, sn):
    """1 if anomalous above normal, 1/2 tie, 0 otherwise; matrix (n_anom, n_norm)."""
    return (sa[:, None] > sn[None, :]).astype(float) + 0.5 * (sa[:, None] == sn[None, :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="rtF"); ap.add_argument("--out", default="rtG_analysis")
    ap.add_argument("--f_analysis", default="rtF_analysis/per_category_seed.csv", help="for the built-in check")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    from multiprocessing import Pool
    expected = {"mvtec_ad": 15, "visa": 12}
    jobs = []
    for ds, ncat in expected.items():
        for s in args.seeds:
            fs = sorted(glob.glob(f"{args.root}/{ds}_seed{s}/rtF_*.npz"))
            assert len(fs) == ncat, f"{ds} seed {s}: {len(fs)} tables, expected {ncat}"
            jobs += [(ds, s, f) for f in fs]
    res = {}
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(process_file, jobs):
            res[(r["ds"], r["seed"], r["cat"])] = r
            print(f"  done: {r['ds']} seed {r['seed']} {r['cat']}", flush=True)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)

    # ---------- built-in check: official top-1 % reproduces the F analysis ----------
    def auroc(r, sc, a="top1% (official)"):
        y = r["labels"]; s = r["agg"][sc][a]; P = pair_state(s[y == 1], s[y == 0]); return P.mean() * 100
    if os.path.exists(args.f_analysis):
        fa = pd.read_csv(args.f_analysis).set_index(["dataset", "seed", "category", "variant"])
        worst = max(abs(auroc(r, sc) - fa.loc[(k[0], k[1], k[2], sc), "i_auroc"]) for k, r in res.items() for sc in SCORERS)
        assert worst < 1e-6, f"top-1 % I-AUROC differs from the F analysis by {worst}"
        print(f"Check: official top-1 % I-AUROC reproduces the F analysis (max difference {worst:.1e} points)")
    else:
        print(f"Check skipped: {args.f_analysis} not found")

    nseed = len(args.seeds)
    # ---------- D1 pair decomposition ----------
    d1 = []
    for ds, ncat in expected.items():
        keys = sorted(k for k in res if k[0] == ds)
        for A, B in CONTRASTS:
            acc = dict(fixed=0.0, broken=0.0, fix_anom=0.0, fix_norm=0.0, brk_anom=0.0, brk_norm=0.0, w_fix=0.0, w_brk=0.0, n_fixed=0, n_broken=0, n_pairs=0)
            delta_direct = 0.0
            for k in keys:
                r = res[k]; y = r["labels"]
                sA, sB = r["agg"][A]["top1% (official)"], r["agg"][B]["top1% (official)"]
                w = 1.0 / ((y == 1).sum() * (y == 0).sum()) / (ncat * nseed) * 100      # points of mean I-AUROC
                PA, PB = pair_state(sA[y == 1], sA[y == 0]), pair_state(sB[y == 1], sB[y == 0])
                D = PB - PA
                # percentiles against the normal images only: anomalous = share of normals outranked (ties 1/2);
                # normal = mid-rank among the other normals. Both moving at once is captured by the two changes.
                def pct(s):
                    sN = s[y == 0]; n0 = len(sN)
                    pa = ((s[y == 1][:, None] > sN[None, :]).mean(1) + 0.5 * (s[y == 1][:, None] == sN[None, :]).mean(1))
                    pn = (rankdata(sN) - 1) / (n0 - 1)
                    return pa, pn
                (paA, pnA), (paB, pnB) = pct(sA), pct(sB)
                da, dn = (paB - paA)[:, None], (pnB - pnA)[None, :]
                da = np.broadcast_to(da, D.shape); dn = np.broadcast_to(dn, D.shape)
                fx, bk = D > 0, D < 0
                acc["fixed"] += w * D[fx].sum(); acc["broken"] += w * D[bk].sum()
                acc["n_fixed"] += int(fx.sum()); acc["n_broken"] += int(bk.sum()); acc["n_pairs"] += D.size
                acc["fix_anom"] += (w * da[fx]).sum(); acc["fix_norm"] += (w * dn[fx]).sum(); acc["w_fix"] += w * fx.sum()
                acc["brk_anom"] += (w * da[bk]).sum(); acc["brk_norm"] += (w * dn[bk]).sum(); acc["w_brk"] += w * bk.sum()
                delta_direct += (auroc(r, B) - auroc(r, A)) / (ncat * nseed)
            total = acc["fixed"] + acc["broken"]
            assert abs(total - delta_direct) < 1e-9, f"pair decomposition does not add up: {total} vs {delta_direct}"
            d1.append(dict(dataset=ds, contrast=f"{A} -> {B}", delta_I_AUROC=total, fixed_gain=acc["fixed"], broken_loss=acc["broken"],
                           pairs_fixed=acc["n_fixed"], pairs_broken=acc["n_broken"], pairs_total=acc["n_pairs"],
                           broken_dAnomPct=100 * acc["brk_anom"] / acc["w_brk"] if acc["w_brk"] else np.nan,
                           broken_dNormPct=100 * acc["brk_norm"] / acc["w_brk"] if acc["w_brk"] else np.nan,
                           fixed_dAnomPct=100 * acc["fix_anom"] / acc["w_fix"] if acc["w_fix"] else np.nan,
                           fixed_dNormPct=100 * acc["fix_norm"] / acc["w_fix"] if acc["w_fix"] else np.nan))
    d1 = pd.DataFrame(d1); d1.to_csv(f"{args.out}/D1_pairs.csv", index=False)
    print("\n== D1: pair decomposition (points of mean I-AUROC; fixed + broken = change, checked exactly) ==")
    print("   for broken and fixed pairs (pair-weighted means, percentile points, both images may move): dAnomPct = change of the anomalous image's")
    print("   share of normal images it outranks; dNormPct = change of the normal image's mid-rank among the other normal images (> 0 = became a stronger false alarm)")
    print(d1.round(3).to_string(index=False))

    # ---------- per-image tables ----------
    rows = []
    for k, r in res.items():
        y = r["labels"]
        for i in range(len(y)):
            row = dict(dataset=k[0], seed=k[1], category=k[2], label=int(y[i]), area=r["area"][i],
                       bin=BIN_NAMES[size_bin(r["area"][i])] if y[i] == 1 else "normal", no_defect_patch=bool(r["no_defect_patch"][i]))
            for sc in SCORERS:
                row[f"prec_{sc}"], row[f"cov_{sc}"], row[f"border_{sc}"] = r["prec"][sc][i], r["cov"][sc][i], r["border"][sc][i]
                row[f"iouN0_{sc}"], row[f"D_{sc}"] = r["iou"][sc][i], r["D"][sc][i]
                sN = r["agg"][sc]["top1% (official)"][y == 0]
                s_i = r["agg"][sc]["top1% (official)"][i]
                row[f"u_{sc}"] = ((s_i > sN).mean() + 0.5 * (s_i == sN).mean()) if y[i] == 1 else np.nan
            rows.append(row)
    img = pd.DataFrame(rows); img.to_csv(f"{args.out}/per_image.csv", index=False)
    an = img[img.label == 1]

    # ---------- D2 ----------
    d2 = []
    for ds in expected:
        a_ds = an[an.dataset == ds]
        for b in BIN_NAMES:
            sub = a_ds[a_ds.bin == b]
            row = dict(dataset=ds, bin=b, n_images=len(sub), n_unique_images=len(sub) // nseed)   # same test set in every seed
            for sc in SCORERS:
                row[f"precision_{sc}"] = sub[f"prec_{sc}"].mean(); row[f"coverage_{sc}"] = sub[f"cov_{sc}"].mean()
            d2.append(row)
    d2 = pd.DataFrame(d2); d2.to_csv(f"{args.out}/D2_top1_anomalous.csv", index=False)
    nrm = img[img.label == 0]
    d2n = nrm.groupby("dataset")[[f"border_{sc}" for sc in SCORERS] + [f"iouN0_{sc}" for sc in SCORERS if sc != "N0"]].mean()
    d2n.insert(0, "n_images", nrm.groupby("dataset").size())
    d2n.to_csv(f"{args.out}/D2_top1_normal.csv")
    print("\n== D2: official top-1 % pixel set, anomalous images by defect size (n_images counts image x seed; precision = share of the set inside the defect, coverage = share of the defect inside the set) ==")
    print(d2.round(3).to_string(index=False))
    nt = sum(r["tie_boundary"] for r in res.values()); ntot = sum(len(r["labels"]) for r in res.values()) * len(SCORERS)
    print(f"   (top-1 % sets with tied values at the boundary, broken by pixel index: {nt} of {ntot})")
    print("\n   normal images: share of the top-1 % set in the outer 5 % border band (uniform expectation 0.19) and IoU of the set with N0's set")
    print(d2n.round(3).to_string())

    # ---------- D3 ----------
    d3 = []
    for ds in expected:
        keys = sorted(k for k in res if k[0] == ds)
        for sc in SCORERS:
            hit = sum(res[k]["pooled"][sc][0] for k in keys); tot = sum(res[k]["pooled"][sc][1] for k in keys)
            row = dict(dataset=ds, scorer=sc, pooled_share=hit / tot, per_image_mean=an[an.dataset == ds][f"D_{sc}"].mean())
            for b in BIN_NAMES:
                row[f"per_image_{b}"] = an[(an.dataset == ds) & (an.bin == b)][f"D_{sc}"].mean()
            d3.append(row)
    d3 = pd.DataFrame(d3); d3.to_csv(f"{args.out}/D3_detection_share.csv", index=False)
    print("\n== D3: defect-patch share above own normal 99th percentile: pooled (as in F) vs averaged per image, and per image by size bin ==")
    print(d3.round(3).to_string(index=False))
    nod = an.groupby("dataset").no_defect_patch.agg(["sum", "size"])
    print("   anomalous images (image x seed) with no defect patch on the 48 x 48 grid: " +
          "; ".join(f"{ds} {int(r['sum'])} of {int(r['size'])}" for ds, r in nod.iterrows()))

    # ---------- D4 ----------
    d4 = []
    for ds, ncat in expected.items():
        a_ds = an[an.dataset == ds].copy()
        n_anom = a_ds.groupby(["seed", "category"]).size().rename("n_anom")
        a_ds = a_ds.join(n_anom, on=["seed", "category"])
        a_ds["w"] = 1.0 / a_ds.n_anom / (ncat * nseed) * 100
        for A, B in CONTRASTS:
            a_ds["du"] = a_ds[f"u_{B}"] - a_ds[f"u_{A}"]
            total = (a_ds.w * a_ds.du).sum()
            for b in BIN_NAMES:
                sub = a_ds[a_ds.bin == b]
                d4.append(dict(dataset=ds, contrast=f"{A} -> {B}", bin=b, n_images=len(sub), mean_change_per_image=sub.du.mean() * 100,
                               contribution=(sub.w * sub.du).sum(), total_change=total))
    d4 = pd.DataFrame(d4); d4.to_csv(f"{args.out}/D4_size.csv", index=False)
    chk = d4.groupby(["dataset", "contrast"]).contribution.sum() - d4.groupby(["dataset", "contrast"]).total_change.first()
    assert chk.abs().max() < 1e-9, "size-bin contributions do not add up"
    d1t = d1.set_index(["dataset", "contrast"]).delta_I_AUROC
    assert (d4.groupby(["dataset", "contrast"]).total_change.first() - d1t).abs().max() < 1e-9, "D4 total differs from D1"
    print("\n== D4: change of each anomalous image's own AUROC (share of normal images it outranks), by defect size; contributions add up to the I-AUROC change (checked) ==")
    print(d4.round(3).to_string(index=False))

    # ---------- D5 ----------
    d5 = []
    for ds, ncat in expected.items():
        for sc in SCORERS:
            row = dict(dataset=ds, scorer=sc)
            for a in AGGS:
                row[a] = np.mean([auroc(res[k], sc, a) for k in res if k[0] == ds])
            d5.append(row)
    d5 = pd.DataFrame(d5); d5.to_csv(f"{args.out}/D5_aggregation.csv", index=False)
    print("\n== D5 (diagnostic only, no selection): mean I-AUROC with other aggregations of the same 672 x 672 maps ==")
    print(d5.round(2).to_string(index=False))
    print(f"\nResults saved in {args.out}")


if __name__ == "__main__":
    main()

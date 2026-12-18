"""
Protocol H (frozen 17 December 2026, 15:05): scale headroom and normal-calibrated multiscale maximum.
Diagnostic only, on the saved Protocol F tables (rtF/<dataset>_seed<s>/rtF_<category>.npz). CPU.

Scales: T_a for a in {max, top 0.1 %, top 1 %, top 5 %, top 10 %, mean} on the official 672 x 672 map.
H-A label-assisted scale oracle: mean over anomalous images of max_a u_a(x), u_a = share of normals outranked at scale a.
H-B normal-calibrated multiscale maximum: 5 folds per category and seed (stratified by label, deterministic);
    every image scored with F_a = mid-percentile of T_a among the normals of the other folds; M = max_a F_a.
    Uses labelled normal TEST images for calibration -> relaxes the strict one-shot setting (feasibility diagnostic only).
Decision (S0): headroom = oracle - best fixed scale >= 1.0 on >= 1 dataset; recovery: M - CF(top 1 %) lower 95 % bound > 0
    on >= 1 dataset and > -0.5 on the other, and point gain >= 25 % of headroom on a dataset with headroom.
"""
import argparse, glob, os, zlib
import numpy as np, pandas as pd, cv2

SCORERS = ["S0", "N0", "R10", "R50"]
SCALES = {"max": None, "top0.1%": 0.001, "top1%": 0.01, "top5%": 0.05, "top10%": 0.10, "mean": 1.0}
OFFICIAL = "top1%"
# pixel fraction each scale averages over (max = one pixel of 672 x 672); used by the size oracle
FRACTION = {"max": 1.0 / (672 * 672), "top0.1%": 0.001, "top1%": 0.01, "top5%": 0.05, "top10%": 0.10, "mean": 1.0}


def size_scale(area):
    """scale whose pixel fraction is closest (log) to the true defect area fraction; chosen from the mask, not the scores"""
    a = max(area, FRACTION["max"])
    return min(SCALES, key=lambda s: abs(np.log(a) - np.log(FRACTION[s])))
RES = 672
K_FOLDS = 5
EXPECTED = {"mvtec_ad": 15, "visa": 12}


def post_process(m, res=RES):
    return cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR), (3, 3), 4.0)


def scale_stats(flat):
    """All scale statistics from one post-processed map (one partial sort shared by all top-k means)."""
    n = len(flat)
    kmax = max(1, int(n * 0.10))
    part = np.partition(flat, n - kmax)[n - kmax:]
    part = np.sort(part.astype(np.float64))[::-1]
    out = {}
    for a, fr in SCALES.items():
        if fr is None:
            out[a] = float(part[0])
        elif fr == 1.0:
            out[a] = float(flat.astype(np.float64).mean())
        else:
            out[a] = float(part[:max(1, int(n * fr))].mean())
    return out


def process_file(job):
    ds, seed, f = job
    cat = os.path.basename(f)[len("rtF_"):-len(".npz")]
    d = np.load(f)
    R, cols, grid = d["R"], list(d["col_names"]), tuple(d["grid"])
    labels = d["labels"].astype(int)
    T = {}
    for sc in SCORERS:
        j = cols.index(sc)
        T[sc] = {a: np.zeros(len(labels)) for a in SCALES}
        for i in range(len(labels)):
            st = scale_stats(post_process(R[i, :, j].reshape(grid)).ravel())
            for a in SCALES:
                T[sc][a][i] = st[a]
    area = (d["masks168"] >= 0.5).reshape(len(labels), -1).mean(1)
    return dict(ds=ds, seed=seed, cat=cat, labels=labels, T=T, area=area)


def pair_state(sa, sn):
    return (sa[:, None] > sn[None, :]).astype(float) + 0.5 * (sa[:, None] == sn[None, :])


def mid_pct(values, ref):
    """share of ref below each value, ties 1/2"""
    return (values[:, None] > ref[None, :]).mean(1) + 0.5 * (values[:, None] == ref[None, :]).mean(1)


def folds_for(labels, ds, seed, cat):
    rng = np.random.default_rng([zlib.crc32(f"{ds}/{cat}".encode()), seed, 2026])
    fold = np.empty(len(labels), int)
    for lab in (0, 1):
        idx = np.where(labels == lab)[0]
        idx = idx[rng.permutation(len(idx))]
        fold[idx] = np.arange(len(idx)) % K_FOLDS
    return fold


def crossfit(T_sc, labels, fold, scales):
    """F_a for every image from the normals of the other folds; returns dict scale -> array"""
    F = {a: np.zeros(len(labels)) for a in scales}
    for k in range(K_FOLDS):
        tgt = fold == k
        ref = (fold != k) & (labels == 0)
        for a in scales:
            F[a][tgt] = mid_pct(T_sc[a][tgt], T_sc[a][ref])
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="rtF"); ap.add_argument("--out", default="rtH_analysis")
    ap.add_argument("--f_analysis", default="rtF_analysis/per_category_seed.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    from multiprocessing import Pool
    jobs = []
    for ds, ncat in EXPECTED.items():
        for s in args.seeds:
            fs = sorted(glob.glob(f"{args.root}/{ds}_seed{s}/rtF_*.npz"))
            assert len(fs) == ncat, f"{ds} seed {s}: {len(fs)} tables, expected {ncat}"
            jobs += [(ds, s, f) for f in fs]
    res = {}
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(process_file, jobs):
            res[(r["ds"], r["seed"], r["cat"])] = r
            print(f"  done: {r['ds']} seed {r['seed']} {r['cat']}", flush=True)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    keys = sorted(res)
    for k in keys:
        assert (res[k]["labels"] == 0).sum() >= 2 * K_FOLDS and (res[k]["labels"] == 1).sum() >= 1, f"{k}: too few images"

    # ---------- per-group pair matrices ----------
    # stats per scorer: raw_<a>, cf_<a>, MS (cross-fitted multiscale max); oracle handled separately
    P = {}          # (k, sc, stat) -> pair matrix (n_anom, n_norm)
    oracle = {}     # (k, sc) -> max-over-scales oracle (descriptive, selection-biased)
    size_or = {}    # (k, sc) -> size oracle (decision): scale chosen from the true defect area
    for k in keys:
        r = res[k]; y = r["labels"]; fold = folds_for(y, *k)
        for sc in SCORERS:
            T = r["T"][sc]
            for a in SCALES:
                P[(k, sc, "raw_" + a)] = pair_state(T[a][y == 1], T[a][y == 0])
            F = crossfit(T, y, fold, list(SCALES))
            for a in SCALES:
                P[(k, sc, "cf_" + a)] = pair_state(F[a][y == 1], F[a][y == 0])
            M = np.max(np.stack([F[a] for a in SCALES]), 0)
            P[(k, sc, "MS")] = pair_state(M[y == 1], M[y == 0])
            # code-path check: multiscale max over a single scale == cross-fitted single scale
            F1 = crossfit(T, y, fold, [OFFICIAL])
            assert np.array_equal(np.max(np.stack([F1[OFFICIAL]]), 0), F[OFFICIAL])
            U = np.stack([P[(k, sc, "raw_" + a)].mean(1) for a in SCALES])      # (n_scales, n_anom): u_a(x)
            oracle[(k, sc)] = U.max(0).mean() * 100
            assert oracle[(k, sc)] >= U.mean(1).max() * 100 - 1e-9, "oracle below a fixed scale"
            names = list(SCALES); choice = [names.index(size_scale(a)) for a in r["area"][y == 1]]
            size_or[(k, sc)] = U[choice, np.arange(U.shape[1])].mean() * 100

    def auroc(k, sc, stat):
        return P[(k, sc, stat)].mean() * 100

    # ---------- check: raw official reproduces F ----------
    if os.path.exists(args.f_analysis):
        fa = pd.read_csv(args.f_analysis).set_index(["dataset", "seed", "category", "variant"])
        worst = max(abs(auroc(k, sc, "raw_" + OFFICIAL) - fa.loc[(k[0], k[1], k[2], sc), "i_auroc"]) for k in keys for sc in SCORERS)
        assert worst < 1e-6, f"raw top-1 % differs from the F analysis by {worst}"
        print(f"Check: raw top-1 % I-AUROC reproduces the F analysis (max difference {worst:.1e} points)")
    else:
        print(f"Check skipped: {args.f_analysis} not found")
    print("Check: multiscale maximum over one scale equals the cross-fitted single scale (exact); oracle >= every fixed scale per group")

    # ---------- point estimates ----------
    rows = []
    for ds in EXPECTED:
        dk = [k for k in keys if k[0] == ds]
        for sc in SCORERS:
            row = dict(dataset=ds, scorer=sc)
            for a in SCALES:
                row["raw_" + a] = np.mean([auroc(k, sc, "raw_" + a) for k in dk])
            for a in SCALES:
                row["cf_" + a] = np.mean([auroc(k, sc, "cf_" + a) for k in dk])
            row["MS"] = np.mean([auroc(k, sc, "MS") for k in dk])
            row["oracle_max"] = np.mean([oracle[(k, sc)] for k in dk])
            row["oracle_size"] = np.mean([size_or[(k, sc)] for k in dk])
            best = max(SCALES, key=lambda a: row["raw_" + a])
            row["best_fixed_scale"] = best; row["best_fixed"] = row["raw_" + best]
            row["headroom"] = row["oracle_size"] - row["best_fixed"]
            rows.append(row)
    pt = pd.DataFrame(rows); pt.to_csv(f"{args.out}/H_point.csv", index=False)

    # ---------- bootstrap ----------
    rng = np.random.default_rng(20261217)
    seeds = sorted(set(k[1] for k in keys))
    contrasts = [("MS", "cf_" + OFFICIAL), ("MS", "raw_" + OFFICIAL), ("cf_" + OFFICIAL, "raw_" + OFFICIAL)]
    boot = {(ds, sc, c): np.zeros(args.n_boot) for ds in EXPECTED for sc in SCORERS for c in contrasts}
    seed_draw = rng.integers(0, len(seeds), size=(args.n_boot, len(seeds)))
    seed_w = np.stack([np.bincount(seed_draw[b], minlength=len(seeds)) for b in range(args.n_boot)]).astype(float)  # (B, n_seeds)
    for ds, ncat in EXPECTED.items():
        dk = [k for k in keys if k[0] == ds]
        G = {(sc, c): np.zeros((args.n_boot, len(seeds), ncat)) for sc in SCORERS for c in contrasts}
        cats = sorted(set(k[2] for k in dk))
        for k in dk:
            y = res[k]["labels"]; na, nn = (y == 1).sum(), (y == 0).sum()
            Wa = np.stack([np.bincount(rng.integers(0, na, na), minlength=na) for _ in range(args.n_boot)]).astype(float)
            Wn = np.stack([np.bincount(rng.integers(0, nn, nn), minlength=nn) for _ in range(args.n_boot)]).astype(float)
            si, ci = seeds.index(k[1]), cats.index(k[2])
            for sc in SCORERS:
                for c in contrasts:
                    D = P[(k, sc, c[0])] - P[(k, sc, c[1])]
                    G[(sc, c)][:, si, ci] = ((Wa @ D) * Wn).sum(1) / (na * nn) * 100
        for sc in SCORERS:
            for c in contrasts:
                per_seed = G[(sc, c)].mean(2)                               # (B, n_seeds), categories equal weight
                boot[(ds, sc, c)] = (per_seed * seed_w).sum(1) / seed_w.sum(1)
    brow = []
    for ds in EXPECTED:
        for sc in SCORERS:
            p = pt[(pt.dataset == ds) & (pt.scorer == sc)].iloc[0]
            for c in contrasts:
                point = p[c[0]] - p[c[1]]
                lo, hi = np.percentile(boot[(ds, sc, c)], [2.5, 97.5])
                brow.append(dict(dataset=ds, scorer=sc, contrast=f"{c[0]} - {c[1]}", diff=point, lo95=lo, hi95=hi))
    bt = pd.DataFrame(brow); bt.to_csv(f"{args.out}/H_bootstrap.csv", index=False)

    # ---------- print ----------
    print("\n== H-A: raw single scales; label-assisted oracles; headroom = size oracle - best fixed scale (hindsight) ==")
    print("   oracle_size: each anomalous image uses the scale matching its TRUE defect area, compared with normals at that scale (decision)")
    print("   oracle_max: each anomalous image uses its best scale (selection-biased upper bound; ~+22 points on a pure-null synthetic set)")
    print(pt[["dataset", "scorer"] + ["raw_" + a for a in SCALES] + ["best_fixed_scale", "oracle_size", "headroom", "oracle_max"]].round(2).to_string(index=False))
    print("\n== H-B: cross-fitted (5 folds, labelled normal TEST images; relaxes one-shot) single scales and multiscale maximum MS ==")
    print(pt[["dataset", "scorer"] + ["cf_" + a for a in SCALES] + ["MS"]].round(2).to_string(index=False))
    print("\n== H-B paired bootstrap (2000; seeds and images resampled; folds fixed) ==")
    print(bt.round(2).to_string(index=False))

    # ---------- frozen decision (S0) ----------
    s0 = pt[pt.scorer == "S0"].set_index("dataset")
    b0 = bt[(bt.scorer == "S0") & (bt.contrast == f"MS - cf_{OFFICIAL}")].set_index("dataset")
    head = {ds: s0.loc[ds, "headroom"] >= 1.0 for ds in EXPECTED}
    lb = {ds: b0.loc[ds, "lo95"] for ds in EXPECTED}
    rec_ci = any(lb[d] > 0 and all(lb[o] > -0.5 for o in EXPECTED if o != d) for d in EXPECTED)
    frac = {ds: (b0.loc[ds, "diff"] / s0.loc[ds, "headroom"]) if s0.loc[ds, "headroom"] > 0 else np.nan for ds in EXPECTED}
    rec_frac = any(head[d] and frac[d] >= 0.25 for d in EXPECTED)
    print("\n== Frozen decision (S0; headroom from the size oracle) ==")
    for ds in EXPECTED:
        print(f"  {ds}: headroom {s0.loc[ds, 'headroom']:.2f} ({'>= 1.0' if head[ds] else '< 1.0'}); "
              f"MS - CF(top1%) {b0.loc[ds, 'diff']:+.2f} [{b0.loc[ds, 'lo95']:+.2f}, {b0.loc[ds, 'hi95']:+.2f}]; recovered share {frac[ds]:.2f}")
    go = any(head.values()) and rec_ci and rec_frac
    print(f"  headroom criterion: {'MET' if any(head.values()) else 'NOT MET'}; recovery CI criterion: {'MET' if rec_ci else 'NOT MET'}; "
          f"recovered-share criterion: {'MET' if rec_frac else 'NOT MET'}")
    print(f"  DECISION: {'GO (novelty audit and method design)' if go else 'STOP the aggregation branch'}")
    print(f"\nResults saved in {args.out}")


if __name__ == "__main__":
    main()

"""Analysis of the residual-table experiment (protocol frozen on 13 December). CPU only, no PyTorch."""
import argparse, glob, json, os
import numpy as np, pandas as pd, cv2
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score

TRIM = 0.2
RES = 672


def post_process(m48, res=RES):
    m = cv2.resize(m48.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(m, (3, 3), 4.0)

def topk_mean(arr, frac=0.01):
    flat = arr.ravel(); k = max(1, int(len(flat) * frac))
    return float(np.mean(flat[np.argpartition(flat, -k)[-k:]]))


def trimmed_mean_rows(X, frac=TRIM):
    n = X.shape[0]; g = int(frac * n)
    S = np.sort(X, axis=0)
    return S[g:n - g].mean(axis=0)

def windows(h, w, size):
    r = size // 2; idx = np.full((h * w, size * size), -1, dtype=np.int64)
    for y in range(h):
        for x in range(w):
            ys = np.arange(max(0, y - r), min(h, y + r + 1)); xs = np.arange(max(0, x - r), min(w, x + r + 1))
            ii = (ys[:, None] * w + xs[None, :]).ravel(); idx[y * w + x, : len(ii)] = ii
    return idx

def context_trimmed_means(T, win, frac=TRIM):
    P, A = T.shape
    order = np.argsort(T, axis=0, kind="stable")
    ranks = np.empty_like(order); ranks[order, np.arange(A)[None, :]] = np.arange(P)[:, None]
    S = np.take_along_axis(T, order, axis=0)
    C = np.vstack([np.zeros((1, A)), np.cumsum(S, axis=0)])
    valid = win >= 0; m = valid.sum(1)
    widx = np.where(valid, win, 0)
    rr = np.where(valid[:, :, None], ranks[widx], P + 10**6)
    rv = np.where(valid[:, :, None], T[widx], 0.0)
    rr_sorted = np.sort(rr, axis=1)
    n_keep = P - m; g = (frac * n_keep).astype(np.int64)
    def full_rank_of(target):
        a = np.broadcast_to(target[:, None], (P, A)).copy()
        for j in range(rr_sorted.shape[1]):
            a = np.where(rr_sorted[:, j, :] <= a, a + 1, a)
        return a
    a = full_rank_of(g); b = full_rank_of(n_keep - g)
    tot = np.take_along_axis(C, b, axis=0) - np.take_along_axis(C, a, axis=0)
    inside = (rr >= a[:, None, :]) & (rr < b[:, None, :])
    tot = tot - (rv * inside).sum(1)
    return tot / (n_keep - 2 * g)[:, None]

def variant_maps(R, cols, grid, wins):
    h, w = grid; c = list(cols)
    T = R[:, 2:]
    maps = {"V0": R[:, c.index("aug_tau99")], "V8": R[:, c.index("aug_tau95")], "V1": R[:, c.index("rot000")],
            "V2": T.min(1)}
    sel = {"V3": T.sum(0).argmin(), "V4": np.median(T, 0).argmin(), "V5": trimmed_mean_rows(T).argmin()}
    for k, a in sel.items():
        maps[k] = T[:, a]
    for wname, win in wins.items():
        th = context_trimmed_means(T, win).argmin(1)
        maps[f"V6_{wname}"] = T[np.arange(T.shape[0]), th]
        if wname == "w7":
            Tm = T.reshape(h, w, -1)
            boxes = np.stack([cv2.boxFilter(Tm[:, :, j], -1, (7, 7), normalize=False, borderType=cv2.BORDER_CONSTANT)
                              for j in range(T.shape[1])], -1).reshape(-1, T.shape[1])
            maps["V7"] = boxes[np.arange(T.shape[0]), th] - boxes.min(1)
    return {k: v.reshape(h, w) for k, v in maps.items()}, sel


def aupro(maps168, masks168, fpr_limit=0.3, n_thr=200):
    gt = masks168 >= 0.5
    scores = maps168.astype(np.float64)
    neg = scores[~gt]
    regions = []
    for i in range(len(gt)):
        if gt[i].any():
            lab, n = cc_label(gt[i])
            for r in range(1, n + 1):
                regions.append(np.sort(scores[i][lab == r]))
    if not regions or neg.size == 0:
        return np.nan
    thr = np.quantile(neg, np.linspace(1.0, 1.0 - fpr_limit, n_thr))
    neg_sorted = np.sort(neg)
    fpr = 1.0 - np.searchsorted(neg_sorted, thr, side="right") / neg.size
    pro = np.mean([1.0 - np.searchsorted(r, thr, side="right") / r.size for r in regions], axis=0)
    o = np.argsort(fpr); fpr, pro = fpr[o], pro[o]
    fpr = np.concatenate([[0.0], fpr, [fpr_limit]]); pro = np.concatenate([[pro[0]], pro, [pro[-1]]])
    keep = fpr <= fpr_limit + 1e-12
    return float(np.trapezoid(pro[keep], fpr[keep]) / fpr_limit) if hasattr(np, "trapezoid") else float(np.trapz(pro[keep], fpr[keep]) / fpr_limit)

def fast_auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def process_file(job):
    s, f = job
    cat = os.path.basename(f)[9:-9]; d = np.load(f)
    R, cols, grid = d["R"], d["col_names"], tuple(d["grid"])
    wins = {"w7": windows(*grid, 7), "w3": windows(*grid, 3)}
    labels, defects, masks = d["labels"], d["defects"], d["masks168"]
    img_scores, m168, rows_img, rows_cat, rows_def = {}, {}, [], [], []
    for i in range(len(R)):
        maps, sel = variant_maps(R[i], cols, grid, wins)
        for k, m in maps.items():
            pm = post_process(m)
            img_scores.setdefault(k, []).append(topk_mean(pm))
            m168.setdefault(k, []).append(cv2.resize(pm, (168, 168), interpolation=cv2.INTER_AREA))
        rows_img.append(dict(seed=s, category=cat, idx=i, label=int(labels[i]), defect=str(defects[i]),
                             **{f"pose_{k}": int(v) * 15 for k, v in sel.items()}))
    assert np.allclose(img_scores["V0"], d["check_v0"], rtol=1e-4), f"V0 mismatch {cat} seed {s}"
    assert np.allclose(img_scores["V1"], d["check_v1"], rtol=1e-4), f"V1 mismatch {cat} seed {s}"
    gt84 = np.stack([cv2.resize(m.astype(np.float32), (84, 84), interpolation=cv2.INTER_AREA) for m in masks]) >= 0.5
    for k in img_scores:
        sc = np.array(img_scores[k]); mm = np.stack(m168[k])
        mm84 = np.stack([cv2.resize(x, (84, 84), interpolation=cv2.INTER_AREA) for x in mm])
        rows_cat.append(dict(seed=s, category=cat, variant=k, i_auroc=roc_auc_score(labels, sc) * 100,
                             au_pro=aupro(mm, masks) * 100, p_auroc=fast_auc(gt84.ravel().astype(int), mm84.ravel()) * 100))
        for dname in sorted(set(defects) - {"good"}):
            msk = np.isin(defects, ["good", dname])
            rows_def.append(dict(seed=s, category=cat, defect=dname, variant=k,
                                 auroc=roc_auc_score((defects[msk] == dname).astype(int), sc[msk]) * 100))
        for i, v in enumerate(sc):
            rows_img[i][f"score_{k}"] = v
    return rows_img, rows_cat, rows_def, f"seed {s} {cat} ({len(R)} images)"


def analyze_main(root, seeds, workers):
    from multiprocessing import Pool
    jobs = [(s, f) for s in seeds for f in sorted(glob.glob(f"{root}/main_seed{s}/restable_*_rot0.npz"))]
    assert jobs, f"no residual tables found under {root}/main_seed*"
    rows_img, rows_cat, rows_def = [], [], []
    with Pool(workers) as pool:
        for ri, rc, rd, msg in pool.imap_unordered(process_file, jobs):
            rows_img += ri; rows_cat += rc; rows_def += rd; print("  done:", msg, flush=True)
    return pd.DataFrame(rows_img), pd.DataFrame(rows_cat), pd.DataFrame(rows_def)


def bootstrap(img, a, b, n_boot, rng):
    cats = sorted(img.category.unique()); seeds = sorted(img.seed.unique())
    data = {}
    for (s, c), g in img.groupby(["seed", "category"]):
        g = g.sort_values("idx"); data[(s, c)] = (g.label.values, g[f"score_{a}"].values, g[f"score_{b}"].values)
    out = np.empty(n_boot)
    for t in range(n_boot):
        ss = rng.choice(seeds, len(seeds), replace=True); diffs = []
        for c in cats:
            y = data[(seeds[0], c)][0]
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            ii = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            diffs.append(np.mean([fast_auc(data[(s, c)][0][ii], data[(s, c)][1][ii]) -
                                  fast_auc(data[(s, c)][0][ii], data[(s, c)][2][ii]) for s in ss]))
        out[t] = np.mean(diffs) * 100
    return out


def known_pose(root, seeds):
    rows = []
    for s in seeds:
        base = {}
        for f in sorted(glob.glob(f"{root}/ctrl_seed{s}/restable_*_rot*.npz")):
            name = os.path.basename(f)[9:-4]; cat, rot = name.rsplit("_rot", 1); rot = int(rot)
            d = np.load(f); T = d["R"][:, :, 2:]
            sel = np.array([trimmed_mean_rows(T[i]).argmin() * 15 for i in range(len(T))])
            base.setdefault(cat, {})[rot] = dict(zip(d["paths"], sel))
        for cat, by_rot in base.items():
            if 0 not in by_rot: continue
            for rot in (1, 2, 3):
                if rot not in by_rot: continue
                for p, th in by_rot[rot].items():
                    if p not in by_rot[0]: continue
                    shift = (th - by_rot[0][p]) % 360; expected = 90 * rot
                    err = min(abs(shift - expected), 360 - abs(shift - expected))
                    err90 = min(shift % 90, 90 - shift % 90)
                    rows.append(dict(seed=s, category=cat, rot=rot, shift=shift, error=err,
                                     hit=err <= 15, hit_mod90=err90 <= 15))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="rt"); ap.add_argument("--out", default="rt_analysis")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--pose_hit_threshold", type=float, required=True)
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); rng = np.random.default_rng(0)
    print("== Computing variants ==")
    img, cat, dft = analyze_main(args.root, args.seeds, args.workers)
    img.to_csv(f"{args.out}/per_image.csv", index=False); cat.to_csv(f"{args.out}/per_category_seed.csv", index=False)
    dft.to_csv(f"{args.out}/per_defect_seed.csv", index=False)
    order = ["V0", "V1", "V8", "V2", "V3", "V4", "V5", "V6_w7", "V6_w3", "V7"]
    names = {"V0": "SubspaceAD (aug, tau 0.99)", "V1": "no augmentation", "V8": "aug, tau 0.95", "V2": "per-patch self-explained",
             "V3": "shared pose, sum", "V4": "shared pose, median", "V5": "shared pose, trimmed", "V6_w7": "context, 7x7 (primary)",
             "V6_w3": "context, 3x3", "V7": "gap (diagnostic)"}
    per_seed = cat.groupby(["variant", "seed"])[["i_auroc", "au_pro", "p_auroc"]].mean().reset_index()
    summ = per_seed.groupby("variant").agg(i_auroc=("i_auroc", "mean"), i_sd=("i_auroc", "std"),
                                           au_pro=("au_pro", "mean"), p_auroc=("p_auroc", "mean")).reindex(order)
    summ.insert(0, "name", [names[v] for v in summ.index]); summ.to_csv(f"{args.out}/summary.csv")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print("\n== Mean over the 10 development categories (mean of seed means; sd over seeds) ==")
    print(summ.round(2).to_string())
    pc = cat.groupby(["category", "variant"]).i_auroc.mean().unstack()[order]
    print("\n== I-AUROC per category ==\n" + pc.round(1).to_string()); pc.to_csv(f"{args.out}/per_category.csv")
    dm = dft.groupby(["category", "defect", "variant"]).auroc.mean().unstack()[order]
    dm.to_csv(f"{args.out}/per_defect.csv")
    worse_than_v1 = {v: int(((dm[v] - dm["V1"]) < -1).sum()) for v in order}
    print("\n== Defect types worse than no augmentation (V1) by more than 1 point ==")
    print(", ".join(f"{v}: {n}" for v, n in worse_than_v1.items()))
    print("\n== Paired bootstrap (", args.n_boot, "replicates ) ==")
    comparators = ["V3", "V4", "V5", "V8"]
    best = max(comparators, key=lambda v: summ.loc[v, "i_auroc"])
    boot = {}
    for a, b in [("V6_w7", best), ("V6_w7", "V0"), ("V6_w7", "V1"), ("V6_w3", best), ("V5", "V0"), ("V2", "V0")]:
        x = bootstrap(img, a, b, args.n_boot, rng)
        boot[f"{a} - {b}"] = dict(mean=x.mean(), lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5))
        print(f"  {a:6s} - {b:6s}: {x.mean():+.2f}  95% CI [{np.percentile(x, 2.5):+.2f}, {np.percentile(x, 97.5):+.2f}]", flush=True)
    pd.DataFrame(boot).T.to_csv(f"{args.out}/bootstrap.csv")
    print("\n== Known-pose control (shared pose V5, normal images, exact 90/180/270 deg test rotations) ==")
    kp = known_pose(args.root, args.seeds); kp.to_csv(f"{args.out}/known_pose.csv", index=False)
    kps = kp.groupby("category").agg(n=("hit", "size"), hit_rate=("hit", "mean"), hit_rate_mod90=("hit_mod90", "mean"),
                                     median_error=("error", "median"))
    print(kps.round(3).to_string())
    print("most common estimated shift per category and test rotation (expected 90, 180, 270):")
    print(kp.groupby(["category", "rot"])["shift"].agg(lambda x: x.mode().iloc[0]).unstack().to_string())
    asym = ["screw", "toothbrush", "transistor", "capsule"]
    pose_rate = kp[kp.category.isin(asym)].hit.mean()
    meta = [json.load(open(f)) for f in glob.glob(f"{args.root}/main_seed*/restable_*_rot0.json")]
    cost = pd.DataFrame(meta)[["fit_seconds_aug", "fit_seconds_24_poses", "gpu_scoring_seconds_per_image_all_subspaces", "backbone_seconds_per_image"]].mean()
    print("\n== Cost (mean per category / per image) ==\n" + cost.round(3).to_string())
    print("\n== Go / no-go against the frozen protocol ==")
    b = boot[f"V6_w7 - {best}"]
    checks = [
        (f"Pose identifiable: asymmetric hit rate {pose_rate:.2f} >= {args.pose_hit_threshold}", pose_rate >= args.pose_hit_threshold),
        (f"Primary: V6_w7 - best baseline ({best}) = {b['mean']:+.2f}, CI lower {b['lo']:+.2f} > 0 and mean >= 0.5", b["lo"] > 0 and b["mean"] >= 0.5),
        (f"Screw: V6_w7 {pc.loc['screw', 'V6_w7']:.1f} >= V0 {pc.loc['screw', 'V0']:.1f} - 1.0", pc.loc["screw", "V6_w7"] >= pc.loc["screw", "V0"] - 1.0),
        (f"Hidden defects: V6_w7 {worse_than_v1['V6_w7']} < V0 {worse_than_v1['V0']}", worse_than_v1["V6_w7"] < worse_than_v1["V0"]),
        (f"AU-PRO: V6_w7 {summ.loc['V6_w7', 'au_pro']:.2f} >= V0 {summ.loc['V0', 'au_pro']:.2f} - 0.3", summ.loc["V6_w7", "au_pro"] >= summ.loc["V0", "au_pro"] - 0.3),
    ]
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    print("\nDecision rule: all must pass to proceed to the full method. Results saved in", args.out)


if __name__ == "__main__":
    main()

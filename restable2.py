"""Step 2 (frozen protocol, 14 December): covariance-mixing mechanism. SubspaceAD's own code is not modified."""
import os, sys, time, json, random, argparse, logging
import numpy as np
import cv2
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.subspacead.config import parse_layer_indices
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.core.pca import PCAModel
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.data.transforms import get_augmentation_transform
from src.subspacead.post_process.scoring import calculate_anomaly_scores, post_process_map
from src.subspacead.utils.common import topk_mean

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLS = ["B0", "B1", "M1_hi", "M1_lo", "M2_hi_pp", "M2_lo_pp", "M2_hi_pi", "M2_lo_pi", "M3_hi", "M3_lo",
        "M4_hi_pp", "M4_lo_pp", "M4_hi_pi", "M4_lo_pi", "M5", "M5_hi", "R24", "K24", "K128", "NN"]


def get_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_name", default="mvtec_ad")
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eval_categories", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--debug_limit", type=int, default=None)
    ap.add_argument("--angle_step", type=int, default=15)
    ap.add_argument("--image_res", type=int, default=672)
    ap.add_argument("--layers", default="-12,-13,-14,-15,-16,-17,-18")
    ap.add_argument("--agg_method", default="mean")
    ap.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-giant")
    ap.add_argument("--k_shot", type=int, default=1)
    ap.add_argument("--aug_count", type=int, default=30)
    ap.add_argument("--pca_ev", type=float, default=0.99)
    ap.add_argument("--pca_ev_low", type=float, default=0.95)
    ap.add_argument("--no_aug_categories", nargs="+", default=["transistor"])
    ap.add_argument("--kmeans_iters", type=int, default=50)
    return ap.parse_args()


def extract(extractor, imgs, args, layers):
    tokens, (h_p, w_p), _ = extractor.extract_tokens(
        imgs, args.image_res, layers, args.agg_method, [], False, use_clahe=False, dino_saliency_layer=6)
    return tokens, h_p, w_p


def fit_pca_official(extractor, images_fn, n_images, args, layers, feature_dim, tpi, ev):
    def gen():
        for img in images_fn():
            tok, _, _ = extract(extractor, [img], args, layers)
            yield tok.reshape(-1, feature_dim)
    model = PCAModel(k=None, ev=ev, whiten=False)
    return model, model.fit(gen, feature_dim, n_images * tpi, n_images)


def k_at(w, tau):
    cum = torch.cumsum(w, 0) / torch.sum(w)
    return int(torch.searchsorted(cum, torch.tensor([tau], dtype=cum.dtype, device=cum.device)).item()) + 1


def eig_desc(C):
    w, V = torch.linalg.eigh(C)
    w, V = torch.flip(w, [0]).clamp(min=0), torch.flip(V, [1])
    return w, V


def eff_rank(w):
    return int((w > 1e-6 * w[0]).sum().item()) if w.numel() and w[0] > 0 else 0


def fit_subspace(X, tau):
    n, D = X.shape
    mu = X.mean(0); Xc = X - mu
    if n <= D:
        w, V = eig_desc(Xc @ Xc.T / n)
        r = eff_rank(w)
        U = Xc.T @ V[:, :r] / torch.sqrt(w[:r] * n)[None, :]
        w = w[:r]
        U, _ = torch.linalg.qr(U)
    else:
        w, U = eig_desc(Xc.T @ Xc / n)
    return mu, U, w, k_at(w, tau), eff_rank(w)


def recon_res(X, mu, U):
    D0 = X - mu
    R = D0 - (D0 @ U) @ U.T
    return (R * R).sum(1)


def official_image_score(tokens2d, params, h_p, w_p, res):
    s = calculate_anomaly_scores(tokens2d, params, "reconstruction", 0)
    return topk_mean(post_process_map(s.reshape(h_p, w_p), res), frac=0.01)


def kmeans(X, K, iters, gen):
    N = X.shape[0]; xx = (X * X).sum(1)
    centers = X[torch.randint(N, (1,), generator=gen, device=X.device)]
    d2 = (xx - 2 * X @ centers[0] + (centers[0] * centers[0]).sum()).clamp(min=0)
    for _ in range(1, K):
        idx = torch.multinomial(d2 / d2.sum(), 1, generator=gen)
        c = X[idx]; centers = torch.cat([centers, c], 0)
        d2 = torch.minimum(d2, (xx - 2 * X @ c[0] + (c[0] * c[0]).sum()).clamp(min=0))
    for _ in range(iters):
        dist = xx[:, None] - 2 * X @ centers.T + (centers * centers).sum(1)[None, :]
        lab = dist.argmin(1)
        counts = torch.bincount(lab, minlength=K)
        new = torch.zeros_like(centers).index_add_(0, lab, X) / counts.clamp(min=1)[:, None].float()
        empty = (counts == 0).nonzero().flatten()
        if len(empty):
            far = dist.min(1).values.argsort(descending=True)[: len(empty)]
            new[empty] = X[far]
        if torch.allclose(new, centers):
            break
        centers = new
    dist = xx[:, None] - 2 * X @ centers.T + (centers * centers).sum(1)[None, :]
    return dist.argmin(1)


def to32(mu, U):
    return mu.float(), U.float().contiguous()


def main():
    args = get_cli()
    os.makedirs(args.outdir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    aug_transform = get_augmentation_transform(["rotate"], args.image_res) if args.aug_count > 0 else None
    layers = parse_layer_indices(args.layers)
    extractor = FeatureExtractor(args.model_ckpt)
    categories = sorted(f.name for f in os.scandir(args.dataset_path) if f.is_dir() and f.name != "split_csv")
    missing = set(args.eval_categories) - set(categories)
    assert not missing, f"unknown categories: {missing}"
    angles = list(range(0, 360, args.angle_step))

    for category in categories:
        handler = get_dataset_handler(args.dataset_name, args.dataset_path, category)
        train_paths = handler.get_train_paths()
        cat_aug = aug_transform if category not in args.no_aug_categories else None
        random.shuffle(train_paths)
        train_paths = train_paths[: args.k_shot]
        if category not in args.eval_categories:
            if cat_aug is not None:
                for _ in range(2 * args.aug_count * len(train_paths)):
                    torch.empty(1).uniform_(0.0, 345.0)
            logging.info(f"Skipping {category}: training-image draw and rotation draws replayed")
            continue

        ref_path = train_paths[0]; ref_img = Image.open(ref_path).convert("RGB")
        logging.info(f"=== {category}: reference {os.path.basename(ref_path)} ===")
        tok, h_p, w_p = extract(extractor, [ref_img], args, layers)
        D = tok.shape[-1]; tpi = h_p * w_p
        meta = dict(category=category, seed=args.seed, reference=os.path.basename(ref_path), cols=COLS, fit_seconds={})

        t0 = time.perf_counter()
        n_aug = 1 + (args.aug_count if cat_aug is not None else 0)
        def aug_images():
            imgs = [ref_img]
            if cat_aug is not None:
                imgs += [cat_aug(ref_img) for _ in range(args.aug_count)]
            return imgs
        aug_model, aug_params = fit_pca_official(extractor, aug_images, n_aug, args, layers, D, tpi, args.pca_ev)
        var = aug_model.explained_variance_; cum = torch.cumsum(var, 0) / var.sum()
        k95 = int(torch.searchsorted(cum, torch.tensor([args.pca_ev_low], dtype=cum.dtype, device=cum.device)).item()) + 1
        B0 = to32(torch.as_tensor(aug_params["mu"], device=DEVICE), torch.as_tensor(aug_params["components"][:, : aug_params["k"]], device=DEVICE))
        B1 = to32(torch.as_tensor(aug_params["mu"], device=DEVICE), torch.as_tensor(aug_params["components"][:, :k95], device=DEVICE))
        meta["fit_seconds"]["B0_B1"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        feats = []
        for a in angles:
            img_a = ref_img if a == 0 else TF.rotate(ref_img, a, interpolation=InterpolationMode.NEAREST, expand=False, fill=0)
            t, _, _ = extract(extractor, [img_a], args, layers)
            feats.append(torch.as_tensor(t.reshape(-1, D), dtype=torch.float64, device=DEVICE))
        Xall = torch.cat(feats, 0); A = len(angles); N = Xall.shape[0]
        means = torch.stack([f.mean(0) for f in feats])
        mu_g = Xall.mean(0)
        meta["fit_seconds"]["features_24_views"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        Xc = Xall - mu_g
        S_T = Xc.T @ Xc / N
        S_W = sum((f - m).T @ (f - m) for f, m in zip(feats, means)) / N
        S_B = (means - mu_g).T @ (means - mu_g) / A
        ident_err = float(torch.linalg.norm(S_T - S_W - S_B) / torch.linalg.norm(S_T))
        assert ident_err < 1e-8, f"covariance identity violated: {ident_err}"
        wT, UT = eig_desc(S_T); wW, UW = eig_desc(S_W)
        k_high = k_at(wT, args.pca_ev)
        pose = [fit_subspace(f, args.pca_ev) for f in feats]
        k_low = int(np.median([p[3] for p in pose]))
        cap_hi = [min(k_high, p[4]) for p in pose]
        meta["fit_seconds"]["M1_to_M5"] = round(time.perf_counter() - t0, 2)
        ranks = dict(k_high=k_high, k_low=k_low, eff_total=eff_rank(wT), eff_within=eff_rank(wW),
                     m5_k=[p[3] for p in pose], m5_eff=[p[4] for p in pose], m5_hi_used=cap_hi,
                     m5_hi_capped=int(sum(c < k_high for c in cap_hi)), b0_k=int(aug_params["k"]), b1_k=k95,
                     covariance_identity_rel_error=ident_err,
                     between_rank=eff_rank(eig_desc(S_B)[0]))
        assert k_high <= ranks["eff_total"] and k_high <= ranks["eff_within"], "k_high not supported by M1/M3"

        t0 = time.perf_counter()
        rng = np.random.default_rng(args.seed * 1000 + 7)
        perm = torch.as_tensor(rng.permutation(N), device=DEVICE)
        r24 = [fit_subspace(Xall[perm[i::A]], args.pca_ev) for i in range(A)]
        meta["fit_seconds"]["R24"] = round(time.perf_counter() - t0, 2)
        gen = torch.Generator(device=DEVICE); gen.manual_seed(args.seed * 1000 + 11)
        X32 = Xall.float()
        mix = {}
        for K in (24, 128):
            t0 = time.perf_counter()
            lab = kmeans(X32, K, args.kmeans_iters, gen)
            sizes = torch.bincount(lab, minlength=K)
            mix[K] = [fit_subspace(Xall[lab == j], args.pca_ev) for j in range(K) if sizes[j] > 1]
            ranks[f"K{K}_cluster_size_min_med_max"] = [int(sizes.min()), int(sizes.float().median()), int(sizes.max())]
            ranks[f"K{K}_k_min_med_max"] = [int(min(c[3] for c in mix[K])), int(np.median([c[3] for c in mix[K]])), int(max(c[3] for c in mix[K]))]
            meta["fit_seconds"][f"K{K}"] = round(time.perf_counter() - t0, 2)
        ranks["R24_k_min_med_max"] = [int(min(c[3] for c in r24)), int(np.median([c[3] for c in r24])), int(max(c[3] for c in r24))]
        pool = torch.nn.functional.normalize(X32, dim=1)

        mu32, mg32 = means.float(), mu_g.float()
        UT_hi, UT_lo = UT[:, :k_high].float().contiguous(), UT[:, :k_low].float().contiguous()
        UW_hi, UW_lo = UW[:, :k_high].float().contiguous(), UW[:, :k_low].float().contiguous()
        M5c = [to32(p[0], p[1][:, : p[3]]) for p in pose]
        M5h = [to32(p[0], p[1][:, :c]) for p, c in zip(pose, cap_hi)]
        R24c = [to32(c[0], c[1][:, : c[3]]) for c in r24]
        K24c = [to32(c[0], c[1][:, : c[3]]) for c in mix[24]]
        K128c = [to32(c[0], c[1][:, : c[3]]) for c in mix[128]]
        del pose, r24, mix, UT, UW
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        cap = lambda comps: int(sum(U.shape[1] for _, U in comps))
        meta["total_components"] = dict(B0=int(aug_params["k"]), B1=k95, M1_hi=k_high, M1_lo=k_low, M2_hi=k_high, M2_lo=k_low,
                                        M3_hi=k_high, M3_lo=k_low, M4_hi=k_high, M4_lo=k_low, M5=cap(M5c), M5_hi=cap(M5h),
                                        R24=cap(R24c), K24=cap(K24c), K128=cap(K128c), NN=N)
        n_means = dict(B0=1, B1=1, M1_hi=1, M1_lo=1, M2_hi=A, M2_lo=A, M3_hi=1, M3_lo=1, M4_hi=A, M4_lo=A, M5=A, M5_hi=A,
                       R24=A, K24=len(K24c), K128=len(K128c), NN=0)
        meta["stored_floats"] = {k: D * (v + n_means[k]) if k != "NN" else N * D for k, v in meta["total_components"].items()}
        meta["ranks"] = ranks
        logging.info(f"ranks: {json.dumps(ranks)}")
        del Xall, Xc, S_T, S_W, S_B, X32, feats

        test_paths = handler.get_test_paths()
        if args.debug_limit:
            test_paths = test_paths[: args.debug_limit]
        n = len(test_paths)
        R = np.zeros((n, tpi, len(COLS)), dtype=np.float32)
        masks48 = np.zeros((n, h_p, w_p), dtype=np.float16); masks168 = np.zeros((n, 168, 168), dtype=np.float16)
        check_b0 = np.zeros(n); defects, labels = [], []
        t_var = {c: 0.0 for c in COLS}; t_backbone = 0.0
        def timed(name, fn):
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t = time.perf_counter(); out = fn()
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_var[name] += time.perf_counter() - t
            return out
        for i, path in enumerate(test_paths):
            img = Image.open(path).convert("RGB")
            tb = time.perf_counter()
            tok, _, _ = extract(extractor, [img], args, layers)
            t_backbone += time.perf_counter() - tb
            X2 = tok.reshape(-1, D)
            X = torch.as_tensor(X2, dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                out = {}
                out["B0"] = timed("B0", lambda: recon_res(X, *B0))
                out["B1"] = timed("B1", lambda: recon_res(X, *B1))
                out["M1_hi"] = timed("M1_hi", lambda: recon_res(X, mg32, UT_hi))
                out["M1_lo"] = timed("M1_lo", lambda: recon_res(X, mg32, UT_lo))
                out["M3_hi"] = timed("M3_hi", lambda: recon_res(X, mg32, UW_hi))
                out["M3_lo"] = timed("M3_lo", lambda: recon_res(X, mg32, UW_lo))
                for name, U in (("M2_hi", UT_hi), ("M2_lo", UT_lo), ("M4_hi", UW_hi), ("M4_lo", UW_lo)):
                    Rp = timed(name + "_pp", lambda: torch.stack([recon_res(X, mu32[a], U) for a in range(A)], 1))
                    out[name + "_pp"] = Rp.min(1).values
                    out[name + "_pi"] = Rp[:, Rp.sum(0).argmin()]
                out["M5"] = timed("M5", lambda: torch.stack([recon_res(X, m, U) for m, U in M5c], 1).min(1).values)
                out["M5_hi"] = timed("M5_hi", lambda: torch.stack([recon_res(X, m, U) for m, U in M5h], 1).min(1).values)
                out["R24"] = timed("R24", lambda: torch.stack([recon_res(X, m, U) for m, U in R24c], 1).min(1).values)
                out["K24"] = timed("K24", lambda: torch.stack([recon_res(X, m, U) for m, U in K24c], 1).min(1).values)
                out["K128"] = timed("K128", lambda: torch.stack([recon_res(X, m, U) for m, U in K128c], 1).min(1).values)
                Xn = torch.nn.functional.normalize(X, dim=1)
                out["NN"] = timed("NN", lambda: 1.0 - torch.cat([(Xn[j:j + 512] @ pool.T).max(1).values for j in range(0, len(Xn), 512)]))
                for j, c in enumerate(COLS):
                    R[i, :, j] = out[c].cpu().numpy()
            check_b0[i] = official_image_score(X2, aug_params, h_p, w_p, args.image_res)
            d = os.path.basename(os.path.dirname(path)); defects.append(d); labels.append(int(d != "good"))
            gt = handler.get_ground_truth_path(path)
            if gt and os.path.exists(gt):
                m = (np.array(Image.open(gt).convert("L")) > 0).astype(np.float32)
                masks48[i] = cv2.resize(m, (w_p, h_p), interpolation=cv2.INTER_AREA)
                masks168[i] = cv2.resize(m, (168, 168), interpolation=cv2.INTER_AREA)
            if (i + 1) % 25 == 0 or i + 1 == n:
                logging.info(f"{category}: {i + 1}/{n} test images")
        meta["scoring_seconds_per_image"] = {k: round(v / max(n, 1), 4) for k, v in t_var.items()}
        meta["backbone_seconds_per_image"] = round(t_backbone / max(n, 1), 4)
        meta["n_test"] = n
        out_npz = os.path.join(args.outdir, f"rt2_{category}.npz")
        np.savez(out_npz, R=R, col_names=np.array(COLS), paths=np.array(test_paths), labels=np.array(labels),
                 defects=np.array(defects), masks48=masks48, masks168=masks168, check_b0=check_b0, grid=np.array([h_p, w_p]))
        json.dump(meta, open(os.path.join(args.outdir, f"rt2_{category}.json"), "w"), indent=1)
        logging.info(f"saved {out_npz} ({os.path.getsize(out_npz) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

"""
Protocol F (frozen 16 December 2026, 20:19): feasibility of existing in-between scorers.

For each evaluated category and one seed, from SubspaceAD's exact pipeline (training-image draw and 30 random rotations
replayed exactly as in main.py):
  S0     SubspaceAD squared reconstruction residual (official subspace)
  N0     1-NN on the 31 images of SubspaceAD's covariance pass (= Experiment B bank)
  N30g   1-NN on 30 views rotated by 0, 12, ..., 348 degrees   (subset of N120g's features: nested)
  N120g  1-NN on 120 views rotated by 0, 3, ..., 357 degrees
  P5     ProCon scoring rule: softmax(-d^2 / tau) weights over the 5 nearest (N0 bank), tau = median squared
         neighbour distance over all patches of the test image, residual of the weighted mean
  R{k}   PhysTan rule: ridge reconstruction from the k nearest (N0 bank), lambda = 0.01, k in 2, 5, 10, 20, 50
All neighbour scores are squared Euclidean distances of L2-normalised features (N0 = 2 x Experiment B's NN score).
Saves the raw per-patch scores of every variant for every test image (no aggregation), plus masks and labels.
SubspaceAD's own code is not modified.
"""
import os, sys, time, json, random, argparse, logging
import numpy as np
import torch

COLS = ["S0", "N0", "N30g", "N120g", "P5", "R2", "R5", "R10", "R20", "R50"]
RIDGE_K = [2, 5, 10, 20, 50]
LAMBDA = 0.01
GRID_STEP_FINE, GRID_STEP_COARSE = 3, 12


# ------------------------------------------------------------------ scorers (pure torch, tested separately)
def nn_sqdist(Xn, bank, chunk=512):
    """Squared Euclidean distance of unit rows Xn to the nearest unit row of bank: 2 - 2 max cos, clamped at 0."""
    out = []
    for j in range(0, Xn.shape[0], chunk):
        out.append((2.0 - 2.0 * (Xn[j:j + chunk] @ bank.T).max(1).values).clamp(min=0))
    return torch.cat(out)


def topk_neighbours(Xn, bank, k, chunk=512):
    """Indices and cosine similarities of the k nearest bank rows (descending similarity)."""
    sims, idx = [], []
    for j in range(0, Xn.shape[0], chunk):
        s, i = (Xn[j:j + chunk] @ bank.T).topk(k, dim=1)
        sims.append(s); idx.append(i)
    return torch.cat(sims), torch.cat(idx)


def procon_score(Xn, bank, sims, idx, k=5):
    """ProCon rule on unit features: w ~ exp(-d^2/tau) over the k nearest, tau = median of all squared neighbour
    distances of this image's patches; score = ||x - sum_j w_j m_j||^2."""
    d2 = (2.0 - 2.0 * sims[:, :k]).clamp(min=0)
    tau = torch.quantile(d2.flatten(), 0.5).clamp(min=1e-12)   # standard median (mean of the two middle values)
    w = torch.softmax(-d2 / tau, dim=1)                                   # (P, k)
    xhat = torch.einsum("pk,pkd->pd", w, bank[idx[:, :k]])
    return ((Xn - xhat) ** 2).sum(1), float(tau)


def ridge_score(Xn, bank, idx, k, lam=LAMBDA, chunk=256):
    """PhysTan rule on unit features: w* = (F F^T + lam I)^-1 F x over the k nearest (rows of F); score = ||x - F^T w*||^2.
    Solved in float64."""
    out = []
    for j in range(0, Xn.shape[0], chunk):
        x = Xn[j:j + chunk].double()
        F = bank[idx[j:j + chunk, :k]].double()                            # (c, k, D)
        G = F @ F.transpose(1, 2) + lam * torch.eye(k, dtype=F.dtype, device=F.device)
        b = (F @ x.unsqueeze(2))                                           # (c, k, 1)
        w = torch.linalg.solve(G, b)
        xhat = (F.transpose(1, 2) @ w).squeeze(2)
        out.append(((x - xhat) ** 2).sum(1).float())
    return torch.cat(out)


def recon_res(X, mu, U):
    """Squared reconstruction residual per row, same formula as SubspaceAD (float32)."""
    D0 = X - mu
    R = D0 - (D0 @ U) @ U.T
    return (R * R).sum(1)


def score_all(X, S0, bank31, bank30, bank120):
    """All variants for one image. X: raw float32 tokens (P, D). Banks: unit rows."""
    out = {"S0": recon_res(X, *S0)}
    Xn = torch.nn.functional.normalize(X, dim=1)
    out["N0"] = nn_sqdist(Xn, bank31)
    out["N30g"] = nn_sqdist(Xn, bank30)
    out["N120g"] = nn_sqdist(Xn, bank120)
    kmax = min(max(RIDGE_K), bank31.shape[0])
    sims, idx = topk_neighbours(Xn, bank31, kmax)
    out["P5"], tau = procon_score(Xn, bank31, sims, idx, k=min(5, kmax))
    for k in RIDGE_K:
        out[f"R{k}"] = ridge_score(Xn, bank31, idx, min(k, kmax))
    return out, tau


# ------------------------------------------------------------------ pipeline
def get_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_name", required=True, choices=["mvtec_ad", "visa"])
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--eval_categories", nargs="+", default=None, help="smoke test only; draws of others are replayed")
    ap.add_argument("--debug_limit", type=int, default=None)
    ap.add_argument("--image_res", type=int, default=672)
    ap.add_argument("--layers", default="-12,-13,-14,-15,-16,-17,-18")
    ap.add_argument("--agg_method", default="mean")
    ap.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-giant")
    ap.add_argument("--k_shot", type=int, default=1)
    ap.add_argument("--aug_count", type=int, default=30)
    ap.add_argument("--pca_ev", type=float, default=0.99)
    ap.add_argument("--no_aug_categories", nargs="+", default=["transistor"])
    return ap.parse_args()


def main():
    import cv2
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

    args = get_cli()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)], force=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    aug_transform = get_augmentation_transform(["rotate"], args.image_res) if args.aug_count > 0 else None
    layers = parse_layer_indices(args.layers)
    extractor = FeatureExtractor(args.model_ckpt)
    categories = sorted(f.name for f in os.scandir(args.dataset_path) if f.is_dir() and f.name != "split_csv")
    if args.eval_categories:
        missing = set(args.eval_categories) - set(categories)
        assert not missing, f"unknown categories: {missing}"

    def extract(imgs):
        tokens, (h_p, w_p), _ = extractor.extract_tokens(
            imgs, args.image_res, layers, args.agg_method, [], False, use_clahe=False, dino_saliency_layer=6)
        return tokens, h_p, w_p

    for category in categories:
        handler = get_dataset_handler(args.dataset_name, args.dataset_path, category)
        train_paths = handler.get_train_paths()
        cat_aug = aug_transform if category not in args.no_aug_categories else None
        random.shuffle(train_paths)
        train_paths = train_paths[: args.k_shot]
        if args.eval_categories and category not in args.eval_categories:
            if cat_aug is not None:
                for _ in range(2 * args.aug_count * len(train_paths)):
                    torch.empty(1).uniform_(0.0, 345.0)
            logging.info(f"Skipping {category}: training-image draw and rotation draws replayed")
            continue

        ref_path = train_paths[0]; ref_img = Image.open(ref_path).convert("RGB")
        logging.info(f"=== {category}: reference {os.path.basename(ref_path)} ===")
        tok, h_p, w_p = extract([ref_img]); D = tok.shape[-1]; tpi = h_p * w_p
        meta = dict(category=category, seed=args.seed, reference=os.path.basename(ref_path), cols=COLS,
                    lam=LAMBDA, ridge_k=RIDGE_K, fit_seconds={})

        # ---- S0 and the N0 bank: SubspaceAD's own two-pass fit; the bank is recorded during pass 2 ----
        t0 = time.perf_counter()
        n_aug = 1 + (args.aug_count if cat_aug is not None else 0)
        passes = []
        def gen():
            rec = []; passes.append(rec)
            imgs = [ref_img] + ([cat_aug(ref_img) for _ in range(args.aug_count)] if cat_aug is not None else [])
            for img in imgs:
                t, _, _ = extract([img]); t2 = t.reshape(-1, D)
                rec.append(t2)
                yield t2
        model = PCAModel(k=None, ev=args.pca_ev, whiten=False)
        params = model.fit(gen, D, n_aug * tpi, n_aug)
        assert len(passes) == 2 and len(passes[1]) == n_aug, f"unexpected PCA passes: {[len(p) for p in passes]}"
        S0 = (torch.as_tensor(params["mu"], device=device).float(),
              torch.as_tensor(params["components"][:, : params["k"]], device=device).float().contiguous())
        bank31 = torch.nn.functional.normalize(torch.as_tensor(np.concatenate(passes[1], 0), dtype=torch.float32, device=device), dim=1)
        passes = None
        meta["fit_seconds"]["S0_and_N0_bank"] = round(time.perf_counter() - t0, 2)

        # ---- nested rotation grids (no random draws) ----
        t0 = time.perf_counter()
        if cat_aug is None:
            angles = [0]
        else:
            angles = list(range(0, 360, GRID_STEP_FINE))
        feats = []
        for a in angles:
            img_a = ref_img if a == 0 else TF.rotate(ref_img, a, interpolation=InterpolationMode.NEAREST, expand=False, fill=0)
            t, _, _ = extract([img_a])
            feats.append(torch.nn.functional.normalize(torch.as_tensor(t.reshape(-1, D), dtype=torch.float32, device=device), dim=1))
        bank120 = torch.cat(feats, 0)
        bank30 = torch.cat([f for a, f in zip(angles, feats) if a % GRID_STEP_COARSE == 0], 0)
        del feats
        meta["fit_seconds"]["grid_banks"] = round(time.perf_counter() - t0, 2)
        meta["bank_patches"] = dict(N0=int(bank31.shape[0]), N30g=int(bank30.shape[0]), N120g=int(bank120.shape[0]))
        meta["s0_k"] = int(params["k"])
        logging.info(f"banks {meta['bank_patches']}, S0 k={meta['s0_k']}")

        # ---- test images ----
        test_paths = handler.get_test_paths()
        if args.debug_limit:
            test_paths = test_paths[: args.debug_limit]
        n = len(test_paths)
        R = np.zeros((n, tpi, len(COLS)), dtype=np.float32)
        masks48 = np.zeros((n, h_p, w_p), dtype=np.float16); masks168 = np.zeros((n, 168, 168), dtype=np.float16)
        check_s0 = np.zeros(n); taus = np.zeros(n); defects, labels = [], []
        t_score = t_backbone = 0.0
        for i, path in enumerate(test_paths):
            img = Image.open(path).convert("RGB")
            tb = time.perf_counter(); tok, _, _ = extract([img]); t_backbone += time.perf_counter() - tb
            X2 = tok.reshape(-1, D)
            X = torch.as_tensor(X2, dtype=torch.float32, device=device)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.no_grad():
                out, taus[i] = score_all(X, S0, bank31, bank30, bank120)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_score += time.perf_counter() - ts
            for j, c in enumerate(COLS):
                R[i, :, j] = out[c].cpu().numpy()
            s = calculate_anomaly_scores(X2, params, "reconstruction", 0)
            check_s0[i] = topk_mean(post_process_map(s.reshape(h_p, w_p), args.image_res), frac=0.01)
            d = os.path.basename(os.path.dirname(path)); defects.append(d); labels.append(int(d != "good"))
            gt = handler.get_ground_truth_path(path)
            if gt and os.path.exists(gt):
                m = (np.array(Image.open(gt).convert("L")) > 0).astype(np.float32)
                masks48[i] = cv2.resize(m, (w_p, h_p), interpolation=cv2.INTER_AREA)
                masks168[i] = cv2.resize(m, (168, 168), interpolation=cv2.INTER_AREA)
            if (i + 1) % 25 == 0 or i + 1 == n:
                logging.info(f"{category}: {i + 1}/{n} test images")
        meta["scoring_seconds_per_image_all_variants"] = round(t_score / max(n, 1), 4)
        meta["backbone_seconds_per_image"] = round(t_backbone / max(n, 1), 4)
        meta["n_test"] = n
        meta["procon_tau_median"] = float(np.median(taus))
        out_npz = os.path.join(args.outdir, f"rtF_{category}.npz")
        np.savez(out_npz, R=R, col_names=np.array(COLS), paths=np.array(test_paths), labels=np.array(labels),
                 defects=np.array(defects), masks48=masks48, masks168=masks168, check_s0=check_s0, grid=np.array([h_p, w_p]))
        json.dump(meta, open(os.path.join(args.outdir, f"rtF_{category}.json"), "w"), indent=1)
        logging.info(f"saved {out_npz} ({os.path.getsize(out_npz) / 1e6:.0f} MB)")
        del bank31, bank30, bank120
        if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

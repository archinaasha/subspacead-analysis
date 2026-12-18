"""
Residual-table experiment for the ContextSubspaceAD feasibility study.
For each evaluated category and one seed: reproduces SubspaceAD's training-image draw and its
30 random rotations exactly, fits the augmented PCA (tau 0.99 and 0.95 from the same fit) and one
narrow PCA per pose, and stores each test patch's residual under every subspace.
Nothing in SubspaceAD's own code is modified.
"""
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
ROT90 = {1: Image.Transpose.ROTATE_90, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_270}


def get_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_name", default="mvtec_ad")
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--eval_categories", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--angle_step", type=int, default=15)
    ap.add_argument("--test_rot90", type=int, nargs="+", default=[0], choices=[0, 1, 2, 3])
    ap.add_argument("--normal_only", action="store_true")
    ap.add_argument("--debug_limit", type=int, default=None)
    ap.add_argument("--image_res", type=int, default=672)
    ap.add_argument("--layers", default="-12,-13,-14,-15,-16,-17,-18")
    ap.add_argument("--agg_method", default="mean")
    ap.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-giant")
    ap.add_argument("--k_shot", type=int, default=1)
    ap.add_argument("--aug_count", type=int, default=30)
    ap.add_argument("--pca_ev", type=float, default=0.99)
    ap.add_argument("--pca_ev_low", type=float, default=0.95)
    ap.add_argument("--no_aug_categories", nargs="+", default=["transistor"])
    return ap.parse_args()


def extract(extractor, imgs, args, layers):
    tokens, (h_p, w_p), _ = extractor.extract_tokens(
        imgs, args.image_res, layers, args.agg_method, [], False,
        use_clahe=False, dino_saliency_layer=6)
    return tokens, h_p, w_p


def fit_pca(extractor, images_fn, n_images, args, layers, feature_dim, tokens_per_image, ev):
    def gen():
        for img in images_fn():
            tok, _, _ = extract(extractor, [img], args, layers)
            yield tok.reshape(-1, feature_dim)
    model = PCAModel(k=None, ev=ev, whiten=False)
    params = model.fit(gen, feature_dim, n_images * tokens_per_image, n_images)
    return model, params


def k_for(model, ev):
    var = model.explained_variance_
    cum = torch.cumsum(var, dim=0) / torch.sum(var)
    return int(torch.searchsorted(cum, torch.tensor([ev], dtype=cum.dtype, device=cum.device)).item()) + 1


def official_image_score(tokens2d, params, h_p, w_p, res):
    s = calculate_anomaly_scores(tokens2d, params, "reconstruction", 0)
    m = post_process_map(s.reshape(h_p, w_p), res)
    return topk_mean(m, frac=0.01)


def evaluate(args, handler, category, test_paths, rot, extractor, layers, feature_dim, h_p, w_p, tpi,
             mus, Cs, aug_params, theta_params, col_names, angles, ks, ref_path, t_fit_aug, t_fit_theta):
    if args.normal_only:
        test_paths = [p for p in test_paths if os.path.basename(os.path.dirname(p)) == "good"]
    if args.debug_limit:
        test_paths = test_paths[: args.debug_limit]
    n = len(test_paths)
    R = np.zeros((n, tpi, len(mus)), dtype=np.float32)
    masks48 = np.zeros((n, h_p, w_p), dtype=np.float16); masks168 = np.zeros((n, 168, 168), dtype=np.float16)
    check_v0 = np.zeros(n); check_v1 = np.zeros(n)
    defects, labels = [], []
    t_gpu = 0.0; t_backbone = 0.0
    for i, path in enumerate(test_paths):
        img = Image.open(path).convert("RGB")
        if rot:
            img = img.transpose(ROT90[rot])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        tb = time.perf_counter()
        tok, _, _ = extract(extractor, [img], args, layers)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t_backbone += time.perf_counter() - tb
        X2 = tok.reshape(-1, feature_dim)
        t1 = time.perf_counter()
        X = torch.as_tensor(X2, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            for j, (mu, C) in enumerate(zip(mus, Cs)):
                X0 = X - mu
                D = X0 - (X0 @ C) @ C.T
                R[i, :, j] = (D * D).sum(1).cpu().numpy()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t_gpu += time.perf_counter() - t1
        check_v0[i] = official_image_score(X2, aug_params, h_p, w_p, args.image_res)
        check_v1[i] = official_image_score(X2, theta_params[0], h_p, w_p, args.image_res)
        d = os.path.basename(os.path.dirname(path)); defects.append(d); labels.append(int(d != "good"))
        gt = handler.get_ground_truth_path(path)
        if gt and os.path.exists(gt):
            m = Image.open(gt).convert("L")
            if rot:
                m = m.transpose(ROT90[rot])
            m = (np.array(m) > 0).astype(np.float32)
            masks48[i] = cv2.resize(m, (w_p, h_p), interpolation=cv2.INTER_AREA)
            masks168[i] = cv2.resize(m, (168, 168), interpolation=cv2.INTER_AREA)
        if (i + 1) % 25 == 0 or i + 1 == n:
            logging.info(f"{category}: {i + 1}/{n} test images")
    out = os.path.join(args.outdir, f"restable_{category}_rot{rot}.npz")
    np.savez(out, R=R, col_names=np.array(col_names), angles=np.array(angles), ks=np.array(ks),
             paths=np.array(test_paths), labels=np.array(labels), defects=np.array(defects),
             masks48=masks48, masks168=masks168, check_v0=check_v0, check_v1=check_v1,
             grid=np.array([h_p, w_p]))
    meta = dict(category=category, seed=args.seed, reference=os.path.basename(ref_path), test_rot90=rot,
                normal_only=args.normal_only, n_test=n, ks=ks, col_names=col_names,
                fit_seconds_aug=round(t_fit_aug, 2), fit_seconds_24_poses=round(t_fit_theta, 2),
                gpu_scoring_seconds_per_image_all_subspaces=round(t_gpu / max(n, 1), 4),
                backbone_seconds_per_image=round(t_backbone / max(n, 1), 4))
    json.dump(meta, open(os.path.join(args.outdir, f"restable_{category}_rot{rot}.json"), "w"), indent=1)
    logging.info(f"saved {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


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
    col_names = ["aug_tau99", "aug_tau95"] + [f"rot{a:03d}" for a in angles]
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
        ref_path = train_paths[0]
        ref_img = Image.open(ref_path).convert("RGB")
        logging.info(f"=== {category}: reference {os.path.basename(ref_path)} ===")
        tok, h_p, w_p = extract(extractor, [ref_img], args, layers)
        feature_dim = tok.shape[-1]; tpi = h_p * w_p
        t0 = time.perf_counter()
        n_aug = 1 + (args.aug_count if cat_aug is not None else 0)
        def aug_images():
            imgs = [ref_img]
            if cat_aug is not None:
                imgs += [cat_aug(ref_img) for _ in range(args.aug_count)]
            return imgs
        aug_model, aug_params = fit_pca(extractor, aug_images, n_aug, args, layers, feature_dim, tpi, args.pca_ev)
        k95 = k_for(aug_model, args.pca_ev_low)
        aug95_params = dict(aug_params); aug95_params["components"] = aug_params["components"][:, :k95]
        aug95_params["eigvals"] = aug_params["eigvals"][:k95]; aug95_params["k"] = k95
        t_fit_aug = time.perf_counter() - t0
        t0 = time.perf_counter()
        theta_params = []
        for a in angles:
            img_a = ref_img if a == 0 else TF.rotate(ref_img, a, interpolation=InterpolationMode.NEAREST, expand=False, fill=0)
            _, p = fit_pca(extractor, lambda img_a=img_a: [img_a], 1, args, layers, feature_dim, tpi, args.pca_ev)
            theta_params.append(p)
        t_fit_theta = time.perf_counter() - t0
        all_params = [aug_params, aug95_params] + theta_params
        ks = [int(p["k"]) for p in all_params]
        logging.info(f"k: aug99={ks[0]} aug95={ks[1]} poses min/median/max={min(ks[2:])}/{int(np.median(ks[2:]))}/{max(ks[2:])}")
        mus = [torch.as_tensor(p["mu"], dtype=torch.float32, device=DEVICE) for p in all_params]
        Cs = [torch.as_tensor(p["components"][:, : p["k"]], dtype=torch.float32, device=DEVICE) for p in all_params]
        all_test_paths = handler.get_test_paths()
        for rot in args.test_rot90:
            evaluate(args, handler, category, all_test_paths, rot, extractor, layers, feature_dim, h_p, w_p, tpi,
                     mus, Cs, aug_params, theta_params, col_names, angles, ks, ref_path, t_fit_aug, t_fit_theta)


if __name__ == "__main__":
    main()

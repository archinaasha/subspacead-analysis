"""Experiment B (frozen 15 Dec 2026): add --score_method nn to the official SubspaceAD pipeline.

NN = cosine 1-nearest-neighbour distance (1 - max cosine similarity) of each test patch to the memory bank of ALL
patch features of the reference images that SubspaceAD's own covariance pass used (original + its 30 rotations).
Nothing else changes: same features, sampling, RNG draws, post-processing, image score and metrics. The PCA is still
fitted exactly as before (the bank is only recorded while PCA pass 2 runs), so no RNG draw is added or moved.
Run from $WORK/SubspaceAD. Every edit point must match exactly once, otherwise nothing is written.
"""
import os, sys

MAIN, SCORING, CONFIG = "main.py", "src/subspacead/post_process/scoring.py", "src/subspacead/config.py"

MAIN_OLD = (
    "            pca_model = PCAModel(k=args.pca_dim, ev=args.pca_ev, whiten=args.whiten)\n"
    "            pca_params = pca_model.fit(\n"
    "                feature_generator,\n"
    "                feature_dim,\n"
    "                total_tokens,\n"
    "                num_batches,\n"
    "            )\n"
)
NN_WRAP = (
    "            if args.score_method == \"nn\":\n"
    "                # Experiment B: record the batches of the LAST pass (PCA pass 2) as the memory bank\n"
    "                _nn_store = {}\n"
    "                _nn_inner = feature_generator\n"
    "\n"
    "                def feature_generator():\n"
    "                    _nn_store[\"last\"] = []\n"
    "                    for _b in _nn_inner():\n"
    "                        _nn_store[\"last\"].append(_b)\n"
    "                        yield _b\n"
    "\n"
)
NN_BANK = (
    "            if args.score_method == \"nn\":\n"
    "                _bank = torch.as_tensor(np.concatenate(_nn_store[\"last\"], axis=0), dtype=torch.float32, device=DEVICE)\n"
    "                pca_params[\"nn_bank\"] = torch.nn.functional.normalize(_bank, dim=1)\n"
    "                del _bank, _nn_store\n"
    "                logging.info(f\"NN memory bank: {pca_params['nn_bank'].shape[0]} patches\")\n"
)
MAIN_NEW = NN_WRAP + MAIN_OLD + NN_BANK

SC_OLD = '    if "kpca" in pca:\n'
SC_NEW = (
    '    if method == "nn":\n'
    '        return _nn_scores(X, pca["nn_bank"])\n'
    + SC_OLD
)
SC_FUNC_OLD = "def calculate_anomaly_scores(X: np.ndarray, pca: dict, method: str, drop_k: int = 0):\n"
SC_FUNC = (
    "def _nn_scores(X: np.ndarray, bank) -> np.ndarray:\n"
    '    """Experiment B: 1 - max cosine similarity to the L2-normalised memory bank (torch, on the bank\'s device)."""\n'
    "    import torch\n"
    "    Xt = torch.nn.functional.normalize(torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32, device=bank.device), dim=1)\n"
    "    out = torch.cat([(Xt[i : i + 512] @ bank.T).max(1).values for i in range(0, Xt.shape[0], 512)])\n"
    "    return (1.0 - out).cpu().numpy()\n"
    "\n"
    "\n"
)
CF_OLD = 'choices=["reconstruction", "mahalanobis", "cosine", "euclidean", "ppca"],'
CF_NEW = 'choices=["reconstruction", "mahalanobis", "cosine", "euclidean", "ppca", "nn"],'


def main(root="."):
    m, s, c = (open(os.path.join(root, p)).read() for p in (MAIN, SCORING, CONFIG))
    checks = [("main.py PCA fit", m.count(MAIN_OLD)), ("scoring.py router", s.count(SC_OLD)),
              ("scoring.py function", s.count(SC_FUNC_OLD)), ("config.py choices", c.count(CF_OLD)),
              ("not yet patched", int('"nn"' not in m and "_nn_scores" not in s and '"nn"]' not in c))]
    bad = [n for n, k in checks if k != 1]
    if bad:
        sys.exit("NOT PATCHED, nothing written. Problem with: " + ", ".join(bad))
    m = m.replace(MAIN_OLD, MAIN_NEW)
    s = s.replace(SC_OLD, SC_NEW).replace(SC_FUNC_OLD, SC_FUNC + SC_FUNC_OLD)
    c = c.replace(CF_OLD, CF_NEW)
    for p, t in ((MAIN, m), (SCORING, s), (CONFIG, c)):
        compile(t, p, "exec")
        open(os.path.join(root, p), "w").write(t)
    print("nn patch OK: main.py, scoring.py, config.py written")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")

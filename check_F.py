"""Built-in checks for Protocol F tables (CPU). Exits with code 1 if any check fails.
For every rtF_<category>.npz in --tables:
  S0 image scores (from the raw patch scores, official post-processing) must equal the stored SubspaceAD scores,
  check_s0 (official scoring path) must equal them too, N0 / 2 must equal the stored Experiment B NN scores,
  N120g <= N30g for every patch (nested banks), and no column may contain NaN or inf.
With --full (full runs): the set of categories must equal the reference run's set, and each category's test-image
paths must equal the reference's paths exactly (nothing missing, nothing extra).
usage: python check_F.py --tables rtF/mvtec_ad_seed0 --s0_ref 'exp1_A1s/mvtec_ad_k1_seed0/*' --nn_ref 'B/nn/mvtec_ad_k1_seed0/*' [--full]
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--tables", required=True); ap.add_argument("--s0_ref", required=True); ap.add_argument("--nn_ref", required=True)
ap.add_argument("--image_res", type=int, default=672)
ap.add_argument("--full", action="store_true", help="require complete categories and test sets")
args = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.subspacead.post_process.scoring import post_process_map
from src.subspacead.utils.common import topk_mean


def ref_dir(pattern):
    d = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    assert len(d) == 1, f"expected one run folder for {pattern}, found {d}"
    return d[0]


s0_dir, nn_dir = ref_dir(args.s0_ref), ref_dir(args.nn_ref)
files = sorted(glob.glob(os.path.join(args.tables, "rtF_*.npz")))
TOL = 1e-5
fails = 0
if not files:
    print("FAIL: no tables found"); sys.exit(1)
cats_found = [os.path.basename(f)[len("rtF_"):-len(".npz")] for f in files]
if args.full:
    cats_ref = sorted(os.path.basename(p)[len("scores_"):-len(".csv")] for p in glob.glob(os.path.join(s0_dir, "scores_*.csv")))
    cats_nn = sorted(os.path.basename(p)[len("scores_"):-len(".csv")] for p in glob.glob(os.path.join(nn_dir, "scores_*.csv")))
    same = cats_found == cats_ref == cats_nn
    print(f"categories: tables {len(cats_found)}, SubspaceAD reference {len(cats_ref)}, NN reference {len(cats_nn)} -> {'PASS' if same else 'FAIL'}")
    if not same:
        print(f"  missing from tables: {sorted(set(cats_ref) - set(cats_found))}; extra: {sorted(set(cats_found) - set(cats_ref))}")
        fails += 1
for f, cat in zip(files, cats_found):
    d = np.load(f)
    R, cols, (hp, wp) = d["R"], list(d["col_names"]), d["grid"]
    paths = [str(p) for p in d["paths"]]
    ref_s0_df = pd.read_csv(os.path.join(s0_dir, f"scores_{cat}.csv")).set_index("path")
    ref_nn_df = pd.read_csv(os.path.join(nn_dir, f"scores_{cat}.csv")).set_index("path")
    complete = (sorted(paths) == sorted(ref_s0_df.index) == sorted(ref_nn_df.index)) if args.full else \
               (set(paths) <= set(ref_s0_df.index) and set(paths) <= set(ref_nn_df.index))
    if not complete:
        print(f"{cat:12s} FAIL: test-image paths do not match the reference ({len(paths)} in table, {len(ref_s0_df)} in reference)")
        fails += 1
        continue
    img = lambda j: np.array([topk_mean(post_process_map(R[i, :, j].reshape(hp, wp), args.image_res), frac=0.01) for i in range(len(R))])
    s0, n0 = img(cols.index("S0")), img(cols.index("N0")) / 2.0
    ref_s0, ref_nn = ref_s0_df.loc[paths, "score"].values, ref_nn_df.loc[paths, "score"].values
    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
    e_s0, e_chk, e_nn = rel(s0, ref_s0), rel(d["check_s0"], ref_s0), rel(n0, ref_nn)
    nested = bool((R[:, :, cols.index("N120g")] <= R[:, :, cols.index("N30g")] + 1e-6).all())
    finite = bool(np.isfinite(R).all())
    ok = e_s0 <= TOL and e_chk <= TOL and e_nn <= TOL and nested and finite
    fails += not ok
    print(f"{cat:12s} n={len(R):4d} | S0 vs stored {e_s0:.1e} | official path vs stored {e_chk:.1e} | N0/2 vs Exp. B {e_nn:.1e} "
          f"| nested {nested} | finite {finite} | {'PASS' if ok else 'FAIL'}")
print(f"{len(files)} tables checked; " + ("ALL PASS" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)

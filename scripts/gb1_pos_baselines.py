# -*- coding: utf-8 -*-
"""GB1 position-aware baselines (additive one-hot, pairwise epistatic, quadratic AAC).

Usage:
    python scripts/gb1_pos_baselines.py --splits_dir splits/splits --out_dir results/gb1pos
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import probe_suite as ps

POS = [39, 40, 41, 54]  # 1-based mutable sites in the 100-aa truncated GB1 sequence
AA = ps.AA_STD
AAI = {a: i for i, a in enumerate(AA)}


def onehot_pos(seqs):
    n = len(seqs)
    blocks = []
    for p in POS:
        M = np.zeros((n, 20), dtype=np.float64)
        for i, s in enumerate(seqs):
            a = s[p - 1]
            if a in AAI:
                M[i, AAI[a]] = 1.0
        blocks.append(M)
    return np.concatenate(blocks, axis=1)


def pairwise_pos(seqs):
    oh = onehot_pos(seqs)
    blocks = [oh]
    for i in range(4):
        for j in range(i + 1, 4):
            A = oh[:, 20 * i : 20 * (i + 1)]
            B = oh[:, 20 * j : 20 * (j + 1)]
            blocks.append((A[:, :, None] * B[:, None, :]).reshape(len(seqs), 400))
    return np.concatenate(blocks, axis=1)


def sp(a, b):
    r = spearmanr(a, b)[0]
    return float(r) if np.isfinite(r) else float("nan")


def eval_ridge(X, y, tr, te, alpha=1.0):
    sc = StandardScaler().fit(X[tr])
    Xs = sc.transform(X)
    m = Ridge(alpha=alpha).fit(Xs[tr], y[tr])
    return m.predict(Xs[te])


def boot_ci(pred, y, rng, n_boot=1000):
    n = len(y)
    vals = np.array([sp(pred[idx], y[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))])
    return np.nanpercentile(vals, [2.5, 97.5])


def paired_delta(pred_a, pred_b, y, rng, n_boot=1000):
    n = len(y)
    d = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        d[k] = sp(pred_a[idx], y[idx]) - sp(pred_b[idx], y[idx])
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(sp(pred_a, y) - sp(pred_b, y)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", default="splits/splits")
    ap.add_argument("--flip_pred_dir", default=None, help="Optional dir containing {split}_predictions.csv for paired tests")
    ap.add_argument("--out_dir", default="results/gb1pos")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows, paired_rows = [], []

    for split in ["two_vs_rest", "three_vs_rest", "low_vs_high"]:
        df = pd.read_csv(os.path.join(args.splits_dir, f"{split}.csv"))
        seqs = np.array([s[:100] for s in df["sequence"].astype(str).str.strip().str.upper()])
        y = df["target"].astype(float).values
        setcol = df["set"].astype(str).str.strip().str.lower().values
        tr = setcol == "train"
        test = setcol == "test"
        feats = {
            "pos_onehot_80": onehot_pos(seqs),
            "pos_onehot_pairwise_2480": pairwise_pos(seqs),
            "aac_quad_nolen_230": ps.aac_quad_matrix(list(seqs), with_len=False, diagonal=True),
            "aac_off_nolen_210": ps.aac_quad_matrix(list(seqs), with_len=False, diagonal=False),
        }
        preds = {"target": y[test]}
        for name, X in feats.items():
            alphas = [1.0] if name != "pos_onehot_pairwise_2480" else [1.0, 10.0, 100.0]
            for a in alphas:
                pred = eval_ridge(X, y, tr, test, alpha=a)
                rng = np.random.default_rng(42)
                rho = sp(pred, y[test])
                lo, hi = boot_ci(pred, y[test], rng, args.n_boot)
                label = name if len(alphas) == 1 else f"{name}_a{a:g}"
                rows.append(dict(split=split, baseline=label, dim=X.shape[1], alpha=a, rho=rho, rho_lo=lo, rho_hi=hi))
                preds[label] = pred
                print(f"{split} | {label:<34} dim={X.shape[1]:<5} rho={rho:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        pd.DataFrame(preds).to_csv(os.path.join(args.out_dir, f"{split}_baselines_predictions.csv"), index=False)

        if args.flip_pred_dir:
            pred_path = os.path.join(args.flip_pred_dir, f"{split}_predictions.csv")
            if os.path.exists(pred_path):
                old = pd.read_csv(pred_path)
                assert np.allclose(np.asarray(old["target"].values), y[test])
                mae_cols = [c for c in old.columns if c.startswith("ckpt_")]
                for base in ["pos_onehot_80", "pos_onehot_pairwise_2480_a1", "pos_onehot_pairwise_2480_a10", "aac_quad_nolen_230"]:
                    for c in mae_cols:
                        rng = np.random.default_rng(42)
                        d, lo, hi = paired_delta(np.asarray(old[c].values), preds[base], y[test], rng, args.n_boot)
                        paired_rows.append(
                            dict(split=split, model=c, baseline=base, drho=d, drho_lo=lo, drho_hi=hi, positive=bool(lo > 0), negative=bool(hi < 0))
                        )

    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "all_baselines.csv"), index=False)
    if paired_rows:
        pd.DataFrame(paired_rows).to_csv(os.path.join(args.out_dir, "all_paired.csv"), index=False)
    print("Saved results to", args.out_dir)


if __name__ == "__main__":
    main()

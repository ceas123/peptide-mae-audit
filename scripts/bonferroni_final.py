# -*- coding: utf-8 -*-
"""Bonferroni-adjusted paired bootstrap intervals on combined peptide probes.

Usage:
    python scripts/bonferroni_final.py --cohort D_orig17 --task amp --probe_dir results/probe_final

Class-stratified paired bootstrap (B=10000, seed=42).
Family size per baseline = n_ckpt x 3 tasks x 2 metrics (102 for D_orig17, 90 for D_clean15).
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

POS = {"amp": "AMP", "afab": "Antifungal", "acp": "ACP"}
CTRL = [
    f"ckpt_ce_maskonly_ls0.1_s{s}_mr{mr}_d256"
    for s in (42, 0, 1)
    for mr in ("0.2", "0.5", "0.75")
]
VAR8 = [
    "ckpt_ce_alltok_ls0.1_1007_162139_mr0.75_d256",
    "ckpt_ce_alltok_nols_0926_075245_mr0.75_d256",
    "ckpt_ce_maskonly_ls0.1_1004_080424_mr0.75_d256",
    "ckpt_ce_maskonly_nols_1004_173748_mr0.75_d256",
    "ckpt_focal_alltok_ls0.1_0924_184623_mr0.75_d256",
    "ckpt_focal_alltok_nols_0925_222713_mr0.75_d256",
    "ckpt_focal_maskonly_ls0.1_0923_191443_mr0.75_d256",
    "ckpt_focal_maskonly_nols_0924_055425_mr0.75_d256",
]
CK = {
    "D_orig17": CTRL + VAR8,
    "D_clean15": [
        f"ckpt_ce_maskonly_ls0.1_s{s}_mr{mr}_d256_clean"
        for s in (42, 0, 1, 2, 3)
        for mr in ("0.2", "0.5", "0.75")
    ],
}
FAMILY = {"D_orig17": 17 * 3 * 2, "D_clean15": 15 * 3 * 2}


def fast_ap_auc(y, s):
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    prec = tp / (tp + fp)
    ap = float(np.sum(prec[ys == 1]) / tp[-1])
    r = rankdata(s)
    npos = float(ys.sum())
    nneg = len(s) - npos
    auc = float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return ap, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["D_orig17", "D_clean15"], required=True)
    ap.add_argument("--task", choices=["amp", "afab", "acp"], required=True)
    ap.add_argument("--probe_dir", default="results/probe_final")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.probe_dir, "bonf_parts")
    os.makedirs(out_dir, exist_ok=True)

    oof = pd.read_csv(os.path.join(args.probe_dir, f"oof_eval_{args.task}_final_mean.csv"))
    ckpts = CK[args.cohort]
    F = FAMILY[args.cohort]
    y = (oof["Label"].astype(str).values == POS[args.task]).astype(float)
    rcols = sorted(
        [c for c in oof.columns if c.startswith("randinit_d256_s")],
        key=lambda c: int(c.split("_s")[-1]),
    )
    bases = {
        "random_ensemble_3": oof[rcols[:3]].mean(axis=1).values,
        "random_ensemble_10": oof[rcols].mean(axis=1).values,
        "aac_off_nolen": oof["aac_off_nolen"].values,
    }
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    npos, nneg = len(pos), len(neg)

    rows = []
    for bname, sb in bases.items():
        ap_b, auc_b = fast_ap_auc(y, sb)
        for c in ckpts:
            sa = oof[c].values
            ap_a, auc_a = fast_ap_auc(y, sa)
            rng = np.random.default_rng(args.seed)
            dap = np.empty(args.n_boot)
            dauc = np.empty(args.n_boot)
            for k in range(args.n_boot):
                idx = np.concatenate([rng.choice(pos, npos, True), rng.choice(neg, nneg, True)])
                yy = y[idx]
                a1, u1 = fast_ap_auc(yy, sa[idx])
                a2, u2 = fast_ap_auc(yy, sb[idx])
                dap[k] = a1 - a2
                dauc[k] = u1 - u2
            for metric, d, pt in (("AP", dap, ap_a - ap_b), ("AUC", dauc, auc_a - auc_b)):
                lo_n, hi_n = np.percentile(d, [2.5, 97.5])
                lo_b, hi_b = np.percentile(d, [100 * 0.05 / F, 100 * (1 - 0.05 / F)])
                verdict = lambda lo, hi: "positive" if lo > 0 else ("negative" if hi < 0 else "spanning")
                rows.append(
                    dict(
                        cohort=args.cohort,
                        task=args.task,
                        baseline=bname,
                        checkpoint=c,
                        metric=metric,
                        delta=pt,
                        nominal_lo=lo_n,
                        nominal_hi=hi_n,
                        nominal_verdict=verdict(lo_n, hi_n),
                        bonf_lo=lo_b,
                        bonf_hi=hi_b,
                        bonf_verdict=verdict(lo_b, hi_b),
                    )
                )
            print(args.cohort, args.task, bname, c, "done", flush=True)
    out_csv = os.path.join(out_dir, f"{args.cohort}_{args.task}.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("Saved", out_csv)


if __name__ == "__main__":
    main()

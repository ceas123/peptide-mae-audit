# -*- coding: utf-8 -*-
"""Summarise paired bootstrap comparisons on strictly length-matched peptide subsets.

Usage:
    python scripts/summarize_lenmatch_final.py --probe_dir results/probe_lenmatch_final
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def batch_ap_auc(y_b, scores_bn):
    _, N = scores_bn.shape
    n_pos = int(y_b.sum())
    n_neg = N - n_pos
    order = np.argsort(-scores_bn, axis=1, kind="mergesort")
    y_sorted = y_b[order]
    tp = np.cumsum(y_sorted, axis=1)
    ranks = np.arange(1, N + 1, dtype=np.float64)[None, :]
    prec = tp / ranks
    ap = (prec * y_sorted).sum(axis=1) / n_pos
    fp = ranks - tp
    auc = ((n_neg - fp) * y_sorted).sum(axis=1) / (n_pos * n_neg)
    return ap, auc


def fast_boot_diffs(y, preds_mat, ref_pred, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    M = preds_mat.shape[0]
    obs_ap = np.array([average_precision_score(y, preds_mat[i]) - average_precision_score(y, ref_pred) for i in range(M)])
    obs_auc = np.array([roc_auc_score(y, preds_mat[i]) - roc_auc_score(y, ref_pred) for i in range(M)])
    idx_pos = rng.choice(pos_idx, size=(B, n_pos), replace=True)
    idx_neg = rng.choice(neg_idx, size=(B, n_neg), replace=True)
    idx_all = np.concatenate([idx_pos, idx_neg], axis=1)
    y_b = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])
    ref_ap_b, ref_auc_b = batch_ap_auc(y_b, ref_pred[idx_all])
    lo_ap, hi_ap = np.empty(M), np.empty(M)
    lo_auc, hi_auc = np.empty(M), np.empty(M)
    for i in range(M):
        ap_b, auc_b = batch_ap_auc(y_b, preds_mat[i][idx_all])
        lo_ap[i], hi_ap[i] = np.percentile(ap_b - ref_ap_b, [2.5, 97.5])
        lo_auc[i], hi_auc[i] = np.percentile(auc_b - ref_auc_b, [2.5, 97.5])
    return (obs_ap, lo_ap, hi_ap), (obs_auc, lo_auc, hi_auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe_dir", default="results/probe_lenmatch_final")
    ap.add_argument("--tag", default="lenmatch_final_mean")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tasks = [
        ("eval_afab_matched", "Antifungal"),
        ("eval_afab_matched_1to1", "Antifungal"),
        ("eval_acp_matched_exact", "ACP"),
    ]
    rows_out = []
    for ds, pos_label in tasks:
        m = pd.read_csv(os.path.join(args.probe_dir, f"metrics_{ds}_{args.tag}.csv"))
        oof = pd.read_csv(os.path.join(args.probe_dir, f"oof_{ds}_{args.tag}.csv"))
        y = (oof["Label"].astype(str) == pos_label).values.astype(int)
        rand_cols = [f"randinit_d256_s{i}" for i in range(10)]
        orig_cols = [s for s in m["source"] if s.startswith("ckpt_") and not s.endswith("_clean")]
        clean_cols = [s for s in m["source"] if s.startswith("ckpt_") and s.endswith("_clean")]
        all_mae_cols = orig_cols + clean_cols
        rand_ens = np.mean([oof[c].values for c in rand_cols], axis=0)
        preds_mat = np.vstack([oof[c].values for c in all_mae_cols])
        for base_name, ref_p in [("rand10_ens", rand_ens), ("aac_off_nolen", oof["aac_off_nolen"].values)]:
            (obs_ap, lo_ap, hi_ap), (obs_auc, lo_auc, hi_auc) = fast_boot_diffs(y, preds_mat, ref_p, B=args.n_boot, seed=args.seed)
            for cohort_name, sl in [("D_orig17", slice(0, len(orig_cols))), ("D_clean15", slice(len(orig_cols), len(all_mae_cols)))]:
                for mname, (obs, lo, hi) in [("AP", (obs_ap[sl], lo_ap[sl], hi_ap[sl])), ("AUC", (obs_auc[sl], lo_auc[sl], hi_auc[sl]))]:
                    for c_name, o, l, h in zip(all_mae_cols[sl], obs, lo, hi):
                        rows_out.append({"dataset": ds, "cohort": cohort_name, "model": c_name, "baseline": base_name, "metric": mname, "diff": o, "ci_lo": l, "ci_hi": h})
    out_csv = os.path.join(args.probe_dir, "summary_paired_lenmatch_final.csv")
    pd.DataFrame(rows_out).to_csv(out_csv, index=False)
    print("Saved", out_csv)


if __name__ == "__main__":
    main()

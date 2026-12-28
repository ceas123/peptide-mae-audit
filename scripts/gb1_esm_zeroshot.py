# -*- coding: utf-8 -*-
"""ESM-2 zero-shot masked-marginal log-odds scoring for FLIP GB1 variants.

Usage:
    python scripts/gb1_esm_zeroshot.py --splits_dir splits/splits --out_dir results/gb1pos \
        --esm8m facebook/esm2_t6_8M_UR50D --esm150m facebook/esm2_t30_150M_UR50D
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForMaskedLM, AutoTokenizer

POS = [39, 40, 41, 54]
AA = list("ACDEFGHIKLMNPQRSTVWY")


def sp(a, b):
    r = spearmanr(a, b)[0]
    return float(r) if np.isfinite(r) else float("nan")


def wt_and_seqs(split_csv):
    df = pd.read_csv(split_csv)
    seqs = df["sequence"].astype(str).str.strip().str.upper().str[:100].values
    arr = np.array([list(s) for s in seqs])
    wt = "".join(pd.Series(arr[:, i]).value_counts().idxmax() for i in range(arr.shape[1]))
    # FLIP GB1 wild-type residues at mutable sites 39, 40, 41, 54: V, D, G, V
    w = list(wt)
    for p_, a_ in zip(POS, "VDGV"):
        w[p_ - 1] = a_
    return df, seqs, "".join(w)


def zeroshot(model_name_or_dir, wt):
    tok = AutoTokenizer.from_pretrained(model_name_or_dir)
    model = AutoModelForMaskedLM.from_pretrained(model_name_or_dir).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    lo = {}
    with torch.no_grad():
        for p in POS:
            s = list(wt)
            s[p - 1] = tok.mask_token
            enc = tok("".join(s), return_tensors="pt").to(dev)
            logits = model(**enc).logits[0]
            mi = enc["input_ids"][0].tolist().index(tok.mask_token_id)
            lp = torch.log_softmax(logits[mi], dim=-1)
            for a in AA:
                lo[(p, a)] = float(lp[tok.convert_tokens_to_ids(a)].cpu())
            lo[(p, "WT")] = lo[(p, wt[p - 1])]
    return lo


def score_variant(seq, wt, lo):
    s = 0.0
    for p in POS:
        a, w = seq[p - 1], wt[p - 1]
        if a != w:
            if a not in AA:
                return np.nan
            s += lo[(p, a)] - lo[(p, w)]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", default="splits/splits")
    ap.add_argument("--out_dir", default="results/gb1pos")
    ap.add_argument("--esm8m", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--esm150m", default="facebook/esm2_t30_150M_UR50D")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for split in ["two_vs_rest", "three_vs_rest", "low_vs_high"]:
        df, seqs, wt = wt_and_seqs(os.path.join(args.splits_dir, f"{split}.csv"))
        y = df["target"].astype(float).values
        test = df["set"].astype(str).str.strip().str.lower().values == "test"
        preds = {"target": y[test]}
        for name, md in [("esm2_8M_zeroshot", args.esm8m), ("esm2_150M_zeroshot", args.esm150m)]:
            lo = zeroshot(md, wt)
            sc = np.array([score_variant(s, wt, lo) for s in seqs])
            preds[name] = sc[test]
            rng = np.random.default_rng(42)
            n = int(test.sum())
            rho = sp(sc[test], y[test])
            bs = np.array([sp(sc[test][i], y[test][i]) for i in (rng.integers(0, n, n) for _ in range(args.n_boot))])
            lo_ci, hi_ci = np.nanpercentile(bs, [2.5, 97.5])
            rows.append(dict(split=split, baseline=name, dim=1, alpha=np.nan, rho=rho, rho_lo=lo_ci, rho_hi=hi_ci))
            print(f"{split} | {name} rho={rho:+.4f} [{lo_ci:+.4f}, {hi_ci:+.4f}]")
        pd.DataFrame(preds).to_csv(os.path.join(args.out_dir, f"{split}_zeroshot_predictions.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "esm_zeroshot.csv"), index=False)


if __name__ == "__main__":
    main()

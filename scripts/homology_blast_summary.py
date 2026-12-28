# -*- coding: utf-8 -*-
"""Summarise BLASTP homology audit of evaluation peptides against a pretraining corpus.

Expected BLASTP command (NCBI BLAST+):
    blastp -query eval_{task}.faa -db corpus_db -evalue 1e-3 -max_target_seqs 500 \
           -outfmt "6 qseqid sseqid pident length qlen slen evalue bitscore qcovs qstart qend sstart send" \
           -out {task}_vs_corpus.tsv
"""
import argparse
import os
import numpy as np
import pandas as pd

COLS = [
    "qseqid", "sseqid", "pident", "length", "qlen", "slen",
    "evalue", "bitscore", "qcovs", "qstart", "qend", "sstart", "send",
]
TH = [(95, 95), (90, 90), (80, 80), (70, 70), (50, 50), (90, 50), (70, 50)]


def load_tsv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(path, sep="\t", names=COLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_csv", default="data/corpus_orig.csv")
    ap.add_argument("--eval_dir", default=".")
    ap.add_argument("--blast_dir", required=True, help="Directory containing {task}_vs_corpus.tsv")
    ap.add_argument("--tsv_suffix", default="_vs_dorig.tsv")
    ap.add_argument("--out_dir", default="results/homology")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    db = pd.read_csv(args.corpus_csv)
    db_seq = db["Sequence"].astype(str).values

    summary_rows, per_query_frames = [], []
    for task in ["amp", "afab", "acp"]:
        q = pd.read_csv(os.path.join(args.eval_dir, f"eval_{task}.csv"))
        q["qseqid"] = [f"{task}_{i}" for i in range(len(q))]
        q["qlen_true"] = q["Sequence"].astype(str).str.len()
        h = load_tsv(os.path.join(args.blast_dir, f"{task}{args.tsv_suffix}"))
        if len(h):
            h = h.sort_values(["qseqid", "bitscore", "pident", "evalue"], ascending=[True, False, False, True])
            best = h.drop_duplicates("qseqid", keep="first").copy()
            best["db_idx"] = best["sseqid"].str.slice(1).astype(int)
            best["db_seq"] = db_seq[best["db_idx"].values]
        else:
            best = pd.DataFrame(columns=COLS + ["db_idx", "db_seq"])
        q = q.merge(best, on="qseqid", how="left")
        q["has_hit"] = q["sseqid"].notna()
        q["best_identity"] = q["pident"]
        q["best_qcov"] = q["qcovs"]
        q["best_evalue"] = q["evalue"]
        q["exact_string_match"] = q["has_hit"] & (q["Sequence"].astype(str) == q["db_seq"].astype(str))
        q["len_bucket"] = pd.cut(q["qlen_true"], bins=[0, 8, 20, 50, 1000], labels=["5-8", "9-20", "21-50", "51-100"])
        per_query_frames.append(
            q[["qseqid", "Sequence", "Label", "qlen_true", "len_bucket", "has_hit", "sseqid",
               "db_seq", "best_identity", "best_qcov", "best_evalue", "bitscore", "length", "exact_string_match"]]
        )
        frac = lambda mask: round(float(mask.mean()), 4)
        row = {
            "task": task,
            "n": len(q),
            "n_has_hit_e1e3": int(q.has_hit.sum()),
            "frac_has_hit_e1e3": frac(q.has_hit),
            "n_exact_string": int(q.exact_string_match.sum()),
            "frac_exact_string": frac(q.exact_string_match),
        }
        for pid, cov in TH:
            m = q.has_hit & (q.best_identity >= pid) & (q.best_qcov >= cov)
            row[f"n_id>={pid}_cov>={cov}"] = int(m.sum())
            row[f"frac_id>={pid}_cov>={cov}"] = frac(m)
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(os.path.join(args.out_dir, "blast_summary.csv"), index=False)
    pq = pd.concat(per_query_frames, ignore_index=True)
    pq.to_csv(os.path.join(args.out_dir, "blast_per_query_best.csv"), index=False)
    print("Saved BLASTP summaries to", args.out_dir)


if __name__ == "__main__":
    main()

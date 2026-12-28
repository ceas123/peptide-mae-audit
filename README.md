# When Does Masked Pretraining Add Value to Peptide and Protein Representations?

Official source code, curated benchmark datasets, pretraining corpora, audit summaries, and pretrained checkpoints for the study:
**"When Does Masked Pretraining Add Value to Peptide and Protein Representations? Protocol Sensitivity and Compositional Signal Dilution"**.

## Overview

Self-supervised masked pretraining is widely adopted in biological sequence modeling, yet apparent downstream gains are frequently confounded by homologous data leakage, sequence-length disparities, and evaluation protocol choices. Using a lightweight one-dimensional Masked Autoencoder (1D-MAE, 7.96M parameters, $D = 256$) with both original ($D_{\text{orig}}$, $n = 53{,}167$) and decontaminated ($D_{\text{clean}}$, $n = 43{,}846$) pretraining corpora, this repository provides a unified frozen linear-probe benchmarking and mechanistic auditing framework across:

- **Three bioactive peptide classification tasks**: AMP ($n = 8{,}650$), AFAB ($n = 2{,}266$), and ACP ($n = 1{,}000$), plus strictly length-matched sensitivity subsets.
- **Three protein mutational fitness extrapolation splits**: FLIP GB1 (`two_vs_rest`, `three_vs_rest`, `low_vs_high`), evaluated against both compositional and position-aware (additive one-hot, pairwise epistatic, ESM-2 zero-shot, and published FLIP) baselines.

## Pretrained Checkpoints (32 Models Total)

All 32 pretrained 1D-MAE checkpoints ($D = 256$, 7.96M parameters) are hosted via GitHub Releases:

- **Release `v1.0.0` (11 `D_orig` checkpoints)**:
  - Orthogonal $2 \times 2 \times 2$ objective cohort ($r = 0.75$, 8 models): `{ce, focal} × {maskonly, alltok} × {ls0.1, nols}` (`ckpt_*_mr0.75_d256.pt`).
  - Controlled mask-ratio gradient cohort (`seed = 42`, 3 models): $r \in \{0.20, 0.50, 0.75\}$ (`ckpt_ce_maskonly_ls0.1_s42_mr{0.2,0.5,0.75}_d256.pt`).
- **Release `v2.0.0` (21 additional checkpoints)**:
  - Multi-seed `D_orig` controlled cohort (`seed ∈ {0, 1}`, 6 models): `ckpt_ce_maskonly_ls0.1_s{0,1}_mr{0.2,0.5,0.75}_d256.pt`, bringing `D_orig` to 17 checkpoints (3 seeds × 3 mask ratios + 8 objective variants).
  - Decontaminated `D_clean` controlled cohort (`seed ∈ {42, 0, 1, 2, 3}`, 15 models): `ckpt_ce_maskonly_ls0.1_s{42,0,1,2,3}_mr{0.2,0.5,0.75}_d256_clean.pt`.

Download the `.pt` files from the [Releases](https://github.com/ceas123/peptide-mae-audit/releases) page and place `D_orig` checkpoints in `runs/` (or the working directory) and `D_clean` checkpoints in `runs_clean/`.

## Repository Contents

### Curated Peptide Benchmarks & Corpora
- `eval_amp.csv`: Antimicrobial vs. non-AMP background peptide benchmark ($n = 8{,}650$).
- `eval_afab.csv`: Mutually exclusive antifungal vs. antibacterial peptide benchmark ($n = 2{,}266$).
- `eval_acp.csv`: Length-stratified anticancer vs. antibacterial peptide benchmark ($n = 1{,}000$).
- `data/corpus_orig.csv`: Original peptide pretraining corpus $D_{\text{orig}}$ ($n = 53{,}167$).
- `data/corpus_clean.csv`: Decontaminated peptide pretraining corpus $D_{\text{clean}}$ ($n = 43{,}846$, exact matches and 9-mer containment $\ge 0.9$ removed).
- `data/eval_afab_matched.csv`: Strictly length-matched AFAB subset ($n = 743$, 513 vs. 230, KS $= 0.014$).
- `data/eval_afab_matched_1to1.csv`: Balanced 1:1 length-matched AFAB subset ($n = 457$, 230 vs. 227, KS $= 0.030$).
- `data/eval_acp_matched_exact.csv`: Exact per-length 1:1 matched ACP subset ($n = 658$, 329 vs. 329, KS $= 0$).
- `data/flip_published_baselines.csv`: Published FLIP GB1 baselines transcribed from Dallago et al. (Table 4).

### Core Architecture, Pretraining & Probes
- `build_corpus.py`: 9-mer sliding-window homology auditing ($C_9 \ge 0.9$), length-matched negative set construction, and decontaminated corpus generation.
- `model.py`: 1D-MAE backbone ($D = 256$) with deterministic full-sequence unmasked encoding (`encode_full`).
- `pretrainnew.py` / `pretrainold.py`: Controlled pretraining scripts.
- `probe_suite.py`: Unified frozen linear-probe suite (grouped 5-fold × 5-repeat CV, physicochemical descriptor ladder, multi-seed random initialization controls).
- `subspace_probe.py`: Orthogonal subspace attribution ($Z_{\text{span}}$ vs. $Z_{\text{resid}}$) and effective rank (`erank`) analysis.
- `spec_curve.py`: Protocol sensitivity and specification-curve analysis across pooling, metric, and baseline choices.
- `flip_probe.py`: Cross-regime Ridge regression probe on FLIP GB1 mutational fitness extrapolation splits.
- `gb1_subspace_all.py`: Cross-model quadratic composition vs. residual subspace decomposition on GB1.
- `make_paper_figs_tables.py`: Manuscript figure and table generation script.

### Revision & Audit Scripts (`scripts/`)
- `scripts/bonferroni_final.py`: Hierarchical family-wise Bonferroni-adjusted paired bootstrap ($B = 10{,}000$) on combined `D_orig17` and `D_clean15` OOF predictions.
- `scripts/gb1_pos_baselines.py`: Position-specific one-hot (additive 80D), pairwise epistatic (2,480D, $\alpha \in \{1, 10, 100\}$), and diagonal-inclusive quadratic AAC (230D) baselines on FLIP GB1.
- `scripts/gb1_esm_zeroshot.py`: ESM-2 (8M / 150M) wild-type masked-marginal zero-shot log-odds scoring for GB1.
- `scripts/homology_blast_summary.py`: NCBI BLAST+ (`blastp`, $E \le 10^{-3}$) homology audit summarizer against $D_{\text{orig}}$ and $D_{\text{clean}}$.
- `scripts/summarize_lenmatch_final.py`: Paired bootstrap comparison against the 10-seed random-initialization ensemble on strictly length-matched subsets.

### Precomputed Audit Summaries (`results_summary/`)
- `bonferroni_final.csv`: Full Bonferroni-adjusted paired comparisons (`D_orig17` and `D_clean15`).
- `summary_paired_lenmatch_final.csv`: Paired comparisons on strictly length-matched AFAB and ACP subsets.
- `gb1_pos_baselines.csv`, `gb1_esm_zeroshot.csv`, `gb1_orig17_summary.csv`: FLIP GB1 position-aware baselines and multi-seed summary.
- `blast_summary_dorig.csv`, `blast_summary_dclean.csv`, `short_peptide_audit.csv`: BLASTP homology and 5–8 aa short-peptide overlap audits.

## Usage Examples

> **Reproducibility note**: Always set `PYTHONHASHSEED=0` when running `probe_suite.py` to guarantee deterministic tie-breaking in greedy sequence-homology clustering.

1. **Frozen linear probe with 10-seed random-initialization control**
```bash
PYTHONHASHSEED=0 python probe_suite.py --set eval_amp.csv --pos_label AMP --pool mean --feat_reps 1 --folds 5 --repeats 5 --n_boot 1000 --seed 42 --out_root results/probe_amp
```

2. **Hierarchical Bonferroni-adjusted paired bootstrap**
```bash
python scripts/bonferroni_final.py --cohort D_clean15 --task amp --probe_dir results/probe_final
```

3. **Orthogonal subspace attribution (peptide classification)**
```bash
python subspace_probe.py --npz results/probe_amp/features_eval_amp_mean.npz --set eval_amp.csv --pos_label AMP --spans length,physchem,comp_quad,kmer2 --ctrl 1 --out_dir results/subspace_amp
```

4. **FLIP GB1 extrapolation probe & position-aware baselines**
```bash
python flip_probe.py --set splits/splits/low_vs_high.csv --pool mean --alphas 1.0 --n_boot 1000 --out_csv results/flip_low_vs_high.csv
python scripts/gb1_pos_baselines.py --splits_dir splits/splits --out_dir results/gb1pos
python scripts/gb1_esm_zeroshot.py --splits_dir splits/splits --out_dir results/gb1pos
```

## License

This project is released under the MIT License.

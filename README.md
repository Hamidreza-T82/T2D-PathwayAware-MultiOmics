# Pathway-Aware Multi-Omics and Cross-Continent Modeling for Non-Glycemic Type 2 Diabetes Risk Stratification

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.14+ CUDA](https://img.shields.io/badge/PyTorch-2.14%2B%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F4C45.svg)](LICENSE)
[![Reproducibility: SHA-256 Verified](https://img.shields.io/badge/Reproducibility-SHA--256%20Verified-1E3557.svg)](results/artifact_sha256_manifest.tsv)

## Overview

This repository is the **Initial Public Release (`v1.0.0`)** accompanying the manuscript *"Pathway-Aware Multi-Omics and Cross-Continent Modeling for Non-Glycemic Type 2 Diabetes Risk Stratification"*. It provides the end-to-end reproducible computational framework (`GLOBAL_SEED = 2026`; $47/47$ automated verification checks passed) for non-glycemic type 2 diabetes (T2D) risk stratification, mechanistic validation, causal inference, and cross-continent prospective survival modeling across five integrated layers:

1. **Layers 1 & 2 — Multi-Cycle US NHANES & Pathway-Aware Modeling (2011–2023):** Harmonized non-overlapping cohorts across Discovery G+H+I ($N = 3,944$ fasting binary), locked Pre-Pandemic External P ($N = 1,990$; 46 non-glycemic predictors across 6 biological pillars), Post-Pandemic External L ($N = 1,639$; 39 physically measured overlapping features), and a Native All-Comer fasting suite ($N = 6,997$; T2D vs. Normoglycemic + Prediabetes). Evaluates the ontology-constrained six-pillar neural network (`PathwayAware_T2DM_BINN`; 15 bilinear epistatic gates, exact zero off-pathway mask weights, demographic residual skip highway), `Cardiometabolic_SuperLearner` (External P $\mathrm{AUROC} = \mathbf{0.9403}$, 95% CI $0.9304\text{--}0.9497$; survey-weighted $\mathrm{AUROC} = \mathbf{0.9506}$), established non-glycemic clinical screening baselines (ADA Diabetes Risk Test $\mathrm{AUROC} = 0.9018$; adapted non-glycemic FINDRISC $\mathrm{AUROC} = 0.8586$), signal-preserving Gram-matrix confounder orthogonalization ($\Omega_k$; $91.6\%$ Discovery nuisance $R^2$ attenuation, Hedges' $g$ preservation $r = 0.9972$), 19-strata fairness auditing, and Mondrian split-conformal three-zone triage ($94.92\%$ coverage at $\alpha = 0.05$, $74.5\%$ non-deferred, Rule-Out $\mathrm{NPV} = 0.9693$).
2. **Layer 3 — Axiomatic Explainability, Subtyping & Multi-Tissue Transcriptomics:** Combines exact TreeSHAP, second-order TreeSHAP interaction tensors ($\Phi_{j,m}$), 256-point Gauss–Legendre BINN Path-Integrated Gradients, and 1,000-replicate GPU permutation importance (TreeSHAP vs. BINN-IG Spearman $\rho = 0.5526$, Pearson $r = 0.7825$) with Regime B unsupervised T2D subtyping ($K = 3$, External P centroid replication $r = 0.9581$). Validates islet pathway dysregulation across independent human pancreatic islet RNA-seq cohorts (`GSE164416`, $N = 133$, beta-cell identity Hedges' $g = -0.897$, $p = 1.76 \times 10^{-4}$; `GSE159984` single-platform `GPL9115`, $N = 85$, $0/8$ housekeeping false positives, $92.1\%$ FDR-significant directional concordance, platform-balance Fisher $p = 2.13 \times 10^{-6}$) and METSIM subcutaneous adipose tissue (`GSE70353`, $N = 770$, $46/48$ pathway–trait correlations at $\mathrm{FDR} < 0.05$).
3. **Layer 4 — Two-Sample & Multivariable Mendelian Randomization:** Streaming genome-wide causal inference against T2D (`GCST006867`, $N = 655,666$) across 10 cardiometabolic exposures using multiplicative random-effects IVW, outlier-trimmed radial IVW, MR-Egger with Bowden $I^2_{\mathrm{GX}}$, Weighted Median, Steiger directionality filtering, and 5-exposure Sanderson–Windmeijer MVMR across $719$ joint independent instruments (direct $\mathrm{WHR}\ \mathrm{OR} = 2.088$, $p = 9.19 \times 10^{-25}$; $\mathrm{BMI}\ \mathrm{OR} = 1.868$, $p = 1.78 \times 10^{-34}$; $\mathrm{SBP}\ \mathrm{OR} = 1.021$, $p = 6.54 \times 10^{-10}$; $\mathrm{HDL\text{-}C}\ \mathrm{OR} = 0.866$, $p = 2.91 \times 10^{-5}$).
4. **Layer 5 — Multi-Continent Prospective Longitudinal Survival ($N = 231,920$):** Zero-shot cross-ancestry transfer and native 5-fold survival modeling (`Clinical_Baseline_Cox`, `CoxNet`, `XGBoost-Cox`, `PathwayAware_T2DM_DeepSurv`) across East Asia (China Rich Healthcare 15-site cohort, $N = 211,833$, $4,174$ incident T2D; DeepSurv Harrell's $C = \mathbf{0.8452}$, zero-shot $C = 0.8274$), West Asia (Iran Tehran Lipid & Glucose Study, $N = 3,981$, $288$ incident T2D; zero-shot US $\rightarrow$ Iran $C = \mathbf{0.7033}$), and North America (US NHANES CDC NCHS 9-year Linked Mortality, $N = 16,106$, strict out-of-fold scoring on all $3,936$ Discovery-overlapping `SEQN`s; Diabetes-Attributed Mortality $C = \mathbf{0.8437}$, Age/Sex-Adjusted $\mathrm{HR/SD} = \mathbf{3.32}$, $p = 1.88 \times 10^{-18}$).

---

## Repository Directory Tree

```text
.
├── .gitignore
├── LICENSE
├── README.md
├── RELEASE_NOTES.md
├── requirements.txt
├── run_pipeline.py
├── data/
│   └── raw/
│       └── checksums.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── downloader.py
│   ├── stage1_nhanes.py
│   ├── stage2_stats_ortho.py
│   ├── stage3_stability.py
│   ├── stage4_binn_benchmark.py
│   ├── stage5_clinical_utility.py
│   ├── stage6_xai_subtyping.py
│   ├── stage7_omics_mr.py
│   ├── stage8_layer5_survival.py
│   ├── figures.py
│   └── tables_and_ssot.py
├── figures/
│   ├── Fig1_Study_Design_Cohort_Replication_and_Orthogonalization.{png,pdf}
│   ├── Fig2_MultiArchitecture_Benchmark_ROC_and_PR.{png,pdf}
│   ├── Fig3_Inferential_Forest_and_19Strata_Fairness_Audit.{png,pdf}
│   ├── Fig4_Undiagnosed_MedNaive_Conformal_Triage_and_Temporal_Shift.{png,pdf}
│   ├── Fig5_TriModal_XAI_and_SecondOrder_Epistasis.{png,pdf}
│   ├── Fig6_Pancreatic_Islet_and_Adipose_Transcriptomics.{png,pdf}
│   ├── Fig7_Mendelian_Randomization_Causal_Forest_and_MVMR.{png,pdf}
│   ├── Fig8_Prospective_CrossAncestry_DeepSurv_and_US_Mortality.{png,pdf}
│   ├── FigS1_ElasticNet_Stability_Selection_and_1SE_Parsimony.{png,pdf}
│   ├── FigS2_Calibration_DCA_and_WHO_TPP_Compliance.{png,pdf}
│   ├── FigS3_BINN_Pathway_Topology_and_T2D_Phenotypic_Subtypes.{png,pdf}
│   └── FigS4_RegimeB_Subtypes_Complications_and_WeightTrajectory_Epistasis.{png,pdf}
└── results/
    ├── EXECUTIVE_SUMMARY_NOTE.md
    ├── artifact_sha256_manifest.tsv
    ├── manuscript_values.tsv
    ├── results.json
    ├── stage2_univariate_ancova_bayesian.tsv
    ├── stage3_1se_cv_curve.tsv
    ├── stage3_stability_selection.tsv
    ├── stage5_algorithmic_fairness_strata.tsv
    ├── stage5_allcomer_native_vs_twogate.tsv
    ├── stage5_allcomer_spectrum_audit.tsv
    ├── stage5_benchmark_14metrics_10kboot.tsv
    ├── stage5_clinical_baselines_comparison.tsv
    ├── stage5_conformal_triage_policy.tsv
    ├── stage5_dca_discovery.tsv
    ├── stage5_dca_external_l.tsv
    ├── stage5_dca_external_p.tsv
    ├── stage5_delong_nri_idi_bss.tsv
    ├── stage5_orthogonalization_3way_ablation.tsv
    ├── stage5_recalibration_in_the_large.tsv
    ├── stage5_survey_weighted_external.tsv
    ├── stage5_temporal_covariate_shift_psi.tsv
    ├── stage5_who_tpp_audit.tsv
    ├── stage6_biological_synergy_2x2.tsv
    ├── stage6_treeshap_epistasis_pairs.tsv
    ├── stage6_trimodal_xai_importance.tsv
    ├── stage7_adipose_metsim_correlations.tsv
    ├── stage7_mr_multivariable.tsv
    ├── stage7_mr_univariable.tsv
    ├── stage8_layer5_native_survival_benchmark.tsv
    ├── stage8_us_linked_mortality_survival.tsv
    └── tables/
        ├── All_Manuscript_Tables.md
        ├── Table1_Cohort_Characteristics_Weighted_and_Unweighted.{md,tsv}
        ├── Table2_Univariate_ANCOVA_and_Bayesian_Replication.{md,tsv}
        ├── Table3_Stability_Selection_Core_Signature.{md,tsv}
        ├── Table4_MultiArchitecture_Benchmark_Discovery_and_External.{md,tsv}
        ├── Table5_DeLong_cNRI_IDI_and_WHO_TPP_Summary.{md,tsv}
        ├── Table6_Algorithmic_Fairness_19_Strata.{md,tsv}
        ├── Table7_XAI_Attributions_and_Epistatic_Synergy.{md,tsv}
        ├── Table8_Transcriptomic_Islet_and_Adipose_Validation.{md,tsv}
        ├── Table9_Mendelian_Randomization_TwoSample_and_MVMR.{md,tsv}
        ├── Table10_Sensitivity_Arms_LOCO_Conformal_and_Temporal_Shift.{md,tsv}
        ├── Table11_Layer5_Prospective_CrossAncestry_Survival_and_US_Mortality.{md,tsv}
        ├── Table12_RegimeB_T2D_Subtypes_and_Complication_Enrichment.{md,tsv}
        └── TableS1_Epistatic_2x2_Synergy_Matrix.{md,tsv}
```

Large downloaded source archives (`data/raw/*` except `checksums.json`), intermediate `.parquet`/`.npz` caches (`data/processed/`), serialized fold checkpoints (`models/`), and runtime logs (`logs/`) are excluded via `.gitignore` and generated locally when running the full pipeline.

---

## Manuscript Figure & Table Mapping

### Main Figures (`Fig1`–`Fig8`, 1200 DPI PNG + Vector PDF)

| Figure | File Stem (`figures/<stem>.{png,pdf}`) | Description |
|---|---|---|
| **Figure 1** | `Fig1_Study_Design_Cohort_Replication_and_Orthogonalization` | Multi-cycle NHANES inclusion flowchart, Gram-matrix orthogonalization ($\Omega_k$), cross-cohort Hedges' $g$ replication, and frequentist–Bayesian volcano plot |
| **Figure 2** | `Fig2_MultiArchitecture_Benchmark_ROC_and_PR` | Discovery OOF and locked External P ROC/PR curves, complex survey-weighted AUROC, and temporal stability across cycles and sensitivity arms |
| **Figure 3** | `Fig3_Inferential_Forest_and_19Strata_Fairness_Audit` | Exact DeLong superiority forest plot ($\Delta\mathrm{AUROC}$, $\mathrm{cNRI}$, paired JZS $\log_{10}(\mathrm{BF}_{10})$) and 19-strata algorithmic fairness audit (including food security) |
| **Figure 4** | `Fig4_Undiagnosed_MedNaive_Conformal_Triage_and_Temporal_Shift` | Undiagnosed and medication-naive sensitivity audit, Mondrian split-conformal three-zone triage, temporal PSI covariate shift, and intercept-only recalibration-in-the-large |
| **Figure 5** | `Fig5_TriModal_XAI_and_SecondOrder_Epistasis` | Exact TreeSHAP beeswarm, tri-modal XAI concordance (TreeSHAP vs. 256-pt BINN-IG vs. GPU permutation), second-order interaction tensor ($\Phi_{j,m}$), and synergy plots |
| **Figure 6** | `Fig6_Pancreatic_Islet_and_Adipose_Transcriptomics` | Human islet progression (`GSE164416`), cross-cohort DE replication (`GSE159984` `GPL9115`), islet pathway dysregulation, and METSIM adipose (`GSE70353`) correlations |
| **Figure 7** | `Fig7_Mendelian_Randomization_Causal_Forest_and_MVMR` | Two-sample and outlier-trimmed radial IVW MR forest plot, waist-circumference slope/funnel/LOO diagnostics, and 5-exposure MVMR direct causal effects (`GCST006867`) |
| **Figure 8** | `Fig8_Prospective_CrossAncestry_DeepSurv_and_US_Mortality` | Multi-continent prospective Harrell's $C$-index benchmark and Kaplan–Meier risk quartile trajectories (China 211k, Iran TLGS, US NHANES 9-yr mortality) |

### Supplementary Figures (`FigS1`–`FigS4`, 1200 DPI PNG + Vector PDF)

| Figure | File Stem (`figures/<stem>.{png,pdf}`) | Description |
|---|---|---|
| **Supplementary Figure S1** | `FigS1_ElasticNet_Stability_Selection_and_1SE_Parsimony` | $5,000$-iteration CUDA randomized ElasticNet stability ranking ($\Pi_j$), 1-SE parsimony CV curve ($K^*_{1\mathrm{SE}} = 9$), and locked-core VIF audit |
| **Supplementary Figure S2** | `FigS2_Calibration_DCA_and_WHO_TPP_Compliance` | External P decile calibration reliability diagrams, decision curve analysis (DCA), net interventions avoided ($\mathrm{NIA}_{100}$), and frozen-threshold WHO TPP compliance |
| **Supplementary Figure S3** | `FigS3_BINN_Pathway_Topology_and_T2D_Phenotypic_Subtypes` | Learned 6-pillar BINN and epistatic gate weights, Regime B cluster selection ($K = 3$), cross-cohort centroid replication ($r = 0.9581$), and External P subtype profiles |
| **Supplementary Figure S4** | `FigS4_RegimeB_Subtypes_Complications_and_WeightTrajectory_Epistasis` | Subtype insulin-dependency and CKD enrichment, Family History $\times$ 10-yr weight trajectory interaction, $2 \times 2$ Rothman $\mathrm{RERI}$ synergy matrix, and 6-pillar XAI share |

### Manuscript & Supplementary Tables (`Table1`–`Table12`, `TableS1`)

| Table | File Stem (`results/tables/<stem>.{md,tsv}`) | Contents |
|---|---|---|
| **Table 1** | `Table1_Cohort_Characteristics_Weighted_and_Unweighted` | Unweighted and NHANES complex survey-weighted baseline characteristics across Discovery G+H+I, External P, and External L |
| **Table 2** | `Table2_Univariate_ANCOVA_and_Bayesian_Replication` | Univariate Hedges' $g$, multivariable ANCOVA, analytic $-\log_{10}(p)$, and JZS/Gunnel–Dickey $\log_{10}(\mathrm{BF}_{10})$ replication across 46 predictors |
| **Table 3** | `Table3_Stability_Selection_Core_Signature` | Stability selection probabilities ($B = 5,000$), 1-SE core inclusion ($K^*_{1\mathrm{SE}} = 9$), and multicollinearity VIF audit |
| **Table 4** | `Table4_MultiArchitecture_Benchmark_Discovery_and_External` | Multi-architecture benchmark (14 metrics, $10,000$-rep tie-aware bootstrap 95% CIs, ADA & FINDRISC clinical baselines, and survey-weighted metrics) |
| **Table 5** | `Table5_DeLong_cNRI_IDI_and_WHO_TPP_Summary` | Exact DeLong comparisons, $\mathrm{cNRI}$, $\mathrm{IDI}$, paired JZS $\mathrm{BF}_{10}$, DCA/$\mathrm{NIA}_{100}$ vs. Traditional/ADA/FINDRISC, and frozen-threshold WHO TPP compliance |
| **Table 6** | `Table6_Algorithmic_Fairness_19_Strata` | 19-strata fairness audit across Age, Sex, Race/Ethnicity, BMI, Family History, PIR tertiles, and Adult Food Security |
| **Table 7** | `Table7_XAI_Attributions_and_Epistatic_Synergy` | Top-25 tri-modal axiomatic XAI attributions (TreeSHAP, 256-pt BINN-IG, $1,000$-rep GPU permutation) and top second-order interactions ($\Phi_{j,m}$) |
| **Table 8** | `Table8_Transcriptomic_Islet_and_Adipose_Validation` | Human islet (`GSE164416`, `GSE159984` `GPL9115`, platform-confounding audit) and METSIM adipose (`GSE70353`) validation summary |
| **Table 9** | `Table9_Mendelian_Randomization_TwoSample_and_MVMR` | Univariable IVW, outlier-trimmed radial IVW, Weighted Median, MR-Egger, Bowden $I^2_{\mathrm{GX}}$, UKB overlap flags, and 5-exposure MVMR |
| **Table 10** | `Table10_Sensitivity_Arms_LOCO_Conformal_and_Temporal_Shift` | Undiagnosed, medication-naive, non-fasting, $\mathrm{WHR} + \mathrm{hs\text{-}CRP}$, All-Comer Two-Gate vs. Native (Arm 6B), 3-way $\Omega_k$ ablation, LOCO CV, conformal triage, and recalibration |
| **Table 11** | `Table11_Layer5_Prospective_CrossAncestry_Survival_and_US_Mortality` | China 211k and Iran TLGS zero-shot & native 5-fold survival benchmarks (including `Clinical_Baseline_Cox`) and US NHANES 9-year linked mortality (strict OOF audit) |
| **Table 12** | `Table12_RegimeB_T2D_Subtypes_and_Complication_Enrichment` | Regime B $K = 3$ T2D subtype profiles, cross-cohort centroid replication, and insulin-dependency / CKD enrichment |
| **Table S1** | `TableS1_Epistatic_2x2_Synergy_Matrix` | Expanded $2 \times 2$ biological synergy matrix (joint $\mathrm{OR}$, Rothman $\mathrm{RERI}$, and attributable proportion $\mathrm{AP}$ due to interaction) |

All 13 tables are also compiled into [results/tables/All_Manuscript_Tables.md](results/tables/All_Manuscript_Tables.md).

---

## Installation & Usage

### Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
# Optional CUDA-accelerated PyTorch wheel (tested with PyTorch 2.14.1+cu130):
# pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

### CLI Commands

```bash
# 1. Verify SHA-256 checksums across all tracked artifacts & downloaded raw inputs (stdlib only, < 1s)
python run_pipeline.py --verify-manifest

# 2. Regenerate all 12 manuscript figures (Fig1-Fig8, FigS1-FigS4) from frozen results without editing results.json
python run_pipeline.py --figures-only

# 2b. Regenerate a subset of figures
python run_pipeline.py --figures-only --only Fig1 Fig5 FigS1

# 3. Re-export all 13 manuscript tables and SHA-256 manifest from results/results.json
python run_pipeline.py --tables-only

# 4. Run the complete end-to-end 5-layer reproduction pipeline (Stages 0-8, figures, tables, manifest)
python run_pipeline.py
```

---

## Data Availability & Ethics Governance

All 142 active input files are public-access resources automatically retrieved and verified against `data/raw/checksums.json` by `src/downloader.py`:

- **US CDC NHANES (2011–2023):** Cycles G, H, I, P, and L `.xpt` modules plus `RXQ_DRUG.xpt` (`https://wwwn.cdc.gov/nchs/nhanes/`). Standalone Cycle J (2017–2018) is excluded because Cycle P incorporates Cycle J participants ($0$ duplicate `SEQN`).
- **NCBI GEO Transcriptomics:** `GSE164416` ($N = 133$), `GSE159984` (`GPL9115`, $N = 85$; combined platform audit $N = 130$), `Human.GRCh38.p13.annot.tsv.gz`, `GSE70353` ($N = 770$), and `GPL13667`.
- **NHGRI-EBI GWAS Catalog:** Outcome `GCST006867` (T2D, $N = 655,666$) and 10 cardiometabolic exposures (`GCST90014020`, `GCST008996`, `GCST008999`, `GCST006900`, `GCST002216`, `GCST002223`, `GCST002222`, `GCST006624`, `GCST006630`, `GCST90002238`).
- **Prospective Survival Archives:** China Rich Healthcare (`doi:10.5061/dryad.ft8750v`, Zenodo `4997196`, $N = 211,833$), Iran TLGS (`doi:10.5061/dryad.2517b`, Zenodo `4938213`, $N = 3,981$), and CDC NCHS 2019 Public-Use Linked Mortality Files ($N = 16,106$).
- **Ethics & Retracted-Cohort Governance:** Programmatic Dryad API v2 inspection identified `curationStatus: "Retracted"` on the NAGALA archive (`doi:10.5061/dryad.8q0p192`) due to institutional participant-consent restrictions; accordingly, NAGALA was excluded from download and analysis.

## Computational Environment

Primary runs and figure generation were verified on:
- **Python:** `3.12.0` (`Windows-11-10.0.26300`)
- **Deep Learning & GPU:** `PyTorch 2.14.1+cu130`, `CUDA 13.0`, `NVIDIA GeForce RTX 5070 Laptop GPU` (CPU execution is automatically supported when CUDA is unavailable)
- **Core Scientific Stack:** `numpy 2.5.4`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `statsmodels 0.15.0`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `shap 0.54.1`, `matplotlib 3.11.1`, `seaborn 0.13.2`, `pyarrow 26.0.1`

## License & Contact

Released under the [MIT License](LICENSE). For questions or reproducibility inquiries, contact `hamidreza.saber1382@gmail.com`.

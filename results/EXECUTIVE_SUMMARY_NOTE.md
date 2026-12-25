# Executive Research Summary — Unified 5-Layer Cardiometabolic-Familial-Nutritional T2D Pipeline

**Release:** `v1.0.0` (Initial Public Release, 2026-12-25)  
**Single Source of Truth:** `results/results.json` | **Determinism Seed:** `2026` | **Total Subjects Across 5 Layers:** $>265,588$ subjects

---

## 1. Multi-Cycle US NHANES Architecture (2011–2023) & Fold-Isolated Controls (Stages 1–3)
- **Non-Overlapping Multi-Cycle Split (Case B):** Pooled Cycles **G + H + I (2011–2016)** as Multi-Cycle Discovery ($N = 3,944$ fasting binary; $11,519$ full-adult non-fasting), locked **Cycle P (2017–March 2020 Pre-Pandemic)** as Primary Full-Feature Temporal External Validation ($N = 1,990$, $100\%$ 6-pillar parity), and evaluated **Cycle L (2021–2023 Post-Pandemic)** ($N = 1,639$) strictly on its 39 physically measured overlapping features (no missing-by-design imputation). Standalone Cycle J (2017–2018) was excluded ($0$ duplicate `SEQN` across $33,668$ eligible adults).
- **Signal-Preserving Gram Orthogonalization ($\Omega_k$):** Attenuated nuisance socioeconomic/demographic $R^2$ from $0.0360$ to $0.003017$ ($91.6\%$ reduction) while preserving target Hedges' $g$ ($r = 0.9972$).
- **3-Way Confounder Orthogonalization Ablation (External P SuperLearner):** No Ortho $\mathrm{AUROC} = 0.9356$ (worst-stratum $0.8503$), Standard Residualization (no $y$) $\mathrm{AUROC} = 0.9383$ (worst-stratum $0.8594$), Signal-Preserving $\Omega_k$ $\mathrm{AUROC} = \mathbf{0.9403}$ (worst-stratum $0.8665$, smallest gap $0.0883$).
- **Multi-Era Biomarker Replication:** Discovery G+H+I vs. External P Hedges' $g$ Pearson $r = 0.9874$ (Spearman $\rho = 0.9748$, $100.0\%$ FDR-significant directional concordance); Discovery vs. Post-Pandemic Cycle L $r = 0.9509$.
- **5,000-Iteration CUDA Stability Selection (6 Pillars):** Locked core signature $K^*_{1\mathrm{SE}} = 9$ spanning $5/6$ biological pillars (including Pillar 6 `Wt_10yr_Ago_kg`; CV $\mathrm{AUROC} = 0.9138$).

## 2. 6-Pillar BINN, Clinical Baselines, Sensitivity Arms & Conformal Triage (Stages 4–5)
- **Primary External P (2017–2020, $10,000$-Rep GPU Bootstrap 95% CIs):**
  - **`Cardiometabolic_SuperLearner`:** $\mathrm{AUROC} = \mathbf{0.9403}$ ($0.9304\text{--}0.9497$), **Complex Survey-Weighted $\mathrm{AUROC} = 0.9506$** (PSU-Jackknife 95% CI $0.9383\text{--}0.9629$), $\mathrm{Brier} = 0.0959$, $\mathrm{ECE} = 0.0211$.
  - **6-Pillar `PathwayAware_T2DM_BINN` (15 Epistatic Gates, Off-Mask Weight $= 0.0$, Demographic Skip Highway incl. `Age` & `Sex_Female`):** $\mathrm{AUROC} = \mathbf{0.9335}$ ($0.9229\text{--}0.9435$), $\mathrm{ECE} = 0.0232$.
  - **Exact DeLong Superiority vs. Traditional Baseline ($0.8927$):** SuperLearner $\Delta\mathrm{AUROC} = +0.0476$ ($Z = 10.01$, $p = 1.40 \times 10^{-23}$, $\mathrm{cNRI} = +0.982$, Paired Brier $\log_{10}(\mathrm{BF}_{10}) = 24.4$).
  - **Clinical Screening Baselines (External P):** ADA Diabetes Risk Test $\mathrm{AUROC} = \mathbf{0.9018}$ (SuperLearner $\Delta\mathrm{AUROC} = +0.0385$, $Z = 8.45$, $p = 2.86 \times 10^{-17}$); Adapted Non-Glycemic FINDRISC $\mathrm{AUROC} = \mathbf{0.8586}$ (SuperLearner $\Delta\mathrm{AUROC} = +0.0817$, $Z = 12.24$, $p = 1.80 \times 10^{-34}$).
- **LOCO Temporal CV & Post-Pandemic Transport:** Pooled LOCO $\mathrm{AUROC} = \mathbf{0.9270}$; Post-Pandemic Cycle L Overlap SuperLearner $\mathrm{AUROC} = \mathbf{0.9228}$ (Intercept-Only Recalibration-in-the-Large reduced Cycle L $\mathrm{ECE}$ from $0.0402$ to $0.0183$).
- **Awareness, Medication & All-Comer Sensitivity Verification (External P & L):**
  - **Undiagnosed T2D Only (`DIQ010 != 1`, $N = 1,363$):** Frozen SuperLearner $\mathrm{AUROC} = \mathbf{0.9040}$ (Post-Pandemic L Undiagnosed $\mathrm{AUROC} = \mathbf{0.9136}$).
  - **Rx-Verified Cardiometabolic Medication-Naive (`RXQ_RX + RXQ_DRUG`, $N = 1,090$):** Frozen SuperLearner $\mathrm{AUROC} = \mathbf{0.9052}$.
  - **Arm 6 All-Comer Full-Spectrum Screening (Two-Gate Frozen, T2D vs. Normoglycemic + Prediabetes):** External P ($N = 3,858$, US survey-weighted T2D prevalence $16.1\%$) SuperLearner $\mathrm{AUROC} = \mathbf{0.8673}$ (Complex Survey-Weighted $= \mathbf{0.8877}$, vs. Traditional Baseline $0.7970$, DeLong $\Delta\mathrm{AUROC} = +0.0703$, $Z = 12.80$, $p = 1.64 \times 10^{-37}$); All-Comer Undiagnosed T2D $\mathrm{AUROC} = \mathbf{0.8031}$; Post-Pandemic Cycle L All-Comer ($N = 3,014$) $\mathrm{AUROC} = \mathbf{0.8425}$.
  - **Arm 6B Native All-Comer Training ($N = 6,997$ Discovery fasting):** External P SuperLearner $\mathrm{AUROC} = \mathbf{0.8781}$ (vs. Two-Gate $0.8673$, DeLong $p = 1.10 \times 10^{-7}$), $\mathrm{Brier} = 0.1116$ (vs. $0.1722$), $\mathrm{ECE} = 0.0268$ (vs. $0.1892$); External L SuperLearner $\mathrm{AUROC} = \mathbf{0.8556}$ ($\mathrm{ECE} = 0.0562$ vs. $0.2226$).
- **19-Strata Algorithmic Fairness (incl. Food Security `FSQ`):** All 19 External P strata achieved $\mathrm{AUROC} \in [0.8665, 0.9548]$.
- **Mondrian Split Conformal 3-Zone Clinical Triage (External P):**
  - *Primary Two-Gate Cohort ($N = 1,990$):* $\alpha = 0.05$ coverage $= \mathbf{94.92\%}$ ($74.5\%$ non-deferred, Rule-Out $\mathrm{NPV} = 0.9693$); $\alpha = 0.10$ coverage $= \mathbf{91.11\%}$ ($89.2\%$ non-deferred, Rule-Out $\mathrm{NPV} = 0.9473$).
  - *All-Comer Full-Spectrum Screening ($N = 3,858$, All-Comer OOF calibrated):* $\alpha = 0.05$ coverage $= \mathbf{93.81\%}$ (Confident Rule-Out $= 35.5\%$ at $\mathrm{NPV} = 0.9825$, Defer-to-Lab $= 47.6\%$, Non-Deferred $= 52.4\%$); $\alpha = 0.10$ coverage $= \mathbf{88.10\%}$ (Confident Rule-Out $= 43.8\%$ at $\mathrm{NPV} = 0.9716$, Defer-to-Lab $= 30.7\%$).

## 3. Axiomatic XAI, Epistasis, Regime B Subtypes, Multi-Tissue Omics & MR (Stages 6–7)
- **Axiomatic XAI Guarantees:** TreeSHAP additivity error $1.19 \times 10^{-5}$; Interaction tensor symmetry $0.00$; 256-pt 6-Pillar BINN Path-IG completeness $2.28 \times 10^{-6}$ (`Sex_Female` mean $|\mathrm{IG}| = 0.2086$; TreeSHAP vs. BINN-IG Spearman $\rho = 0.5526$, Pearson $r = 0.7825$).
- **Regime B T2D Phenotypic Subtyping ($K = 3$):** External P centroid replication Pearson $r = 0.9581$; insulin-dependency enrichment replicated across Discovery ($\chi^2\ p = 9.26 \times 10^{-12}$) and External P ($p = 8.10 \times 10^{-15}$).
- **Multi-Tissue Functional Genomics:** Human islets (`GSE164416` & `GSE159984` single-platform `GPL9115`, $0/8$ HK false positives in both, cross-cohort $r = 0.4168$, FDR-significant directional concordance $92.1\%$; `GSE159984` platform audit confirmed complete T2D separation on `GPL9115` vs. `GPL16791`, Fisher $p = 2.13 \times 10^{-6}$); METSIM subcutaneous adipose (`GSE70353`, $N = 770$, $46/48$ pathway–trait correlations at $\mathrm{FDR} < 0.05$).
- **Outlier-Robust Two-Sample & Multivariable Mendelian Randomization (T2D `GCST006867`, $N = 655,666$; UKB sample overlap explicitly flagged for `WC`, `WHR`, `WHRadjBMI`, `BMI`, `SBP`, `DBP`, with strong mean $F = 52.8\text{--}71.8$ limiting weak-instrument overlap bias to $\le 1.9\%$, and minimal/no UKB overlap for GLGC lipids and MAGIC `FI`):**
  - **Body Mass Index (GIANT+UKB, $N = 681,275$)** ($670$ IVs, mean $F = 65.8$, $I^2_{\mathrm{GX}} = 89.0\%$): IVW $\mathrm{OR} = \mathbf{2.727}$ (95% CI $2.567\text{--}2.896$, $p = 2.86 \times 10^{-232}$), Outlier-Trimmed Radial IVW $\mathrm{OR} = \mathbf{2.774}$ ($-10$ outliers), Weighted Median $\mathrm{OR} = 2.964$.
  - **Waist Circumference (UKB, $N = 407,661$)** ($356$ IVs, mean $F = 52.8$, $I^2_{\mathrm{GX}} = 80.4\%$): IVW $\mathrm{OR} = \mathbf{3.525}$ (95% CI $3.236\text{--}3.839$, $p = 6.94 \times 10^{-184}$), Outlier-Trimmed Radial IVW $\mathrm{OR} = \mathbf{3.573}$ ($-6$ outliers), Weighted Median $\mathrm{OR} = 3.696$.
  - **Waist-to-Hip Ratio (GIANT+UKB, $N = 697,734$)** ($384$ IVs, mean $F = 55.5$, $I^2_{\mathrm{GX}} = 79.1\%$): IVW $\mathrm{OR} = \mathbf{2.654}$ (95% CI $2.402\text{--}2.932$, $p = 3.14 \times 10^{-82}$), Outlier-Trimmed Radial IVW $\mathrm{OR} = \mathbf{3.043}$ ($-10$ outliers), Weighted Median $\mathrm{OR} = 2.887$.
  - **BMI-Adjusted WHR (GIANT+UKB, $N = 694,649$)** ($349$ IVs, mean $F = 71.8$, $I^2_{\mathrm{GX}} = 89.3\%$): IVW $\mathrm{OR} = \mathbf{1.653}$ (95% CI $1.499\text{--}1.822$, $p = 5.39 \times 10^{-24}$), Outlier-Trimmed Radial IVW $\mathrm{OR} = \mathbf{1.730}$ ($-17$ outliers), Weighted Median $\mathrm{OR} = 1.787$.
  - **Systolic Blood Pressure (ICBP+UKB, $N = 757,601$)** ($500$ IVs, mean $F = 69.0$, $I^2_{\mathrm{GX}} = 89.8\%$): IVW $\mathrm{OR} = \mathbf{1.015}$ (95% CI $1.011\text{--}1.019$, $p = 2.89 \times 10^{-12}$), Outlier-Trimmed Radial IVW $\mathrm{OR} = \mathbf{1.015}$ ($-3$ outliers), Weighted Median $\mathrm{OR} = 1.011$.
  - **Fasting Insulin (MAGIC EUR, $N = 151,013$)** ($31$ IVs, mean $F = 54.6$, $I^2_{\mathrm{GX}} = 77.9\%$): IVW $\mathrm{OR} = \mathbf{8.097}$ (95% CI $4.150\text{--}15.797$, $p = 8.62 \times 10^{-10}$), Outlier-Trimmed Radial IVW $\mathrm{OR} = \mathbf{10.488}$ ($-12$ outliers), Weighted Median $\mathrm{OR} = 15.479$.
- **MVMR Direct Conditional Causal Effects ($719$ Joint IVs, Sanderson–Windmeijer 2021 Conditional $F$):**
  - **Waist-to-Hip Ratio (GIANT+UKB, $N = 697,734$)** (Conditional $F = 10.1$): Direct MVMR $\mathrm{OR} = \mathbf{2.088}$ (95% CI $1.814\text{--}2.403$, $p = 9.19 \times 10^{-25}$).
  - **Body Mass Index (GIANT+UKB, $N = 681,275$)** (Conditional $F = 14.2$): Direct MVMR $\mathrm{OR} = \mathbf{1.868}$ (95% CI $1.690\text{--}2.064$, $p = 1.78 \times 10^{-34}$).
  - **Triglycerides (GLGC, $N = 188,577$)** (Conditional $F = 7.7$, borderline $<10$): Direct MVMR $\mathrm{OR} = \mathbf{0.929}$ (95% CI $0.857\text{--}1.007$, $p = 0.0726$).
  - **HDL Cholesterol (GLGC, $N = 188,577$)** (Conditional $F = 9.8$, borderline $<10$): Direct MVMR $\mathrm{OR} = \mathbf{0.866}$ (95% CI $0.809\text{--}0.926$, $p = 2.91 \times 10^{-5}$).
  - **Systolic Blood Pressure (ICBP+UKB, $N = 757,601$)** (Conditional $F = 19.1$): Direct MVMR $\mathrm{OR} = \mathbf{1.021}$ (95% CI $1.014\text{--}1.027$, $p = 6.54 \times 10^{-10}$).

## 4. Layer 5 Multi-Continent Prospective Longitudinal Survival Validation (Stage 8, $N = 231,920$)
- **Ethics Governance Audit:** Programmatic Dryad API v2 inspection detected `curationStatus: "Retracted"` on NAGALA (`doi:10.5061/dryad.8q0p192`) due to institutional participant-consent restrictions; it was excluded.
- **East Asia — China Rich Healthcare 15-Site Prospective Cohort (`doi:10.5061/dryad.ft8750v`, $N = 211,833$, $4,174$ incident T2D):**
  - **Zero-Shot US $\rightarrow$ China Transfer (No Refitting):** Harrell's $C = \mathbf{0.8274}$ (5-yr IPCW $\mathrm{AUROC} = 0.8334$, Q4 vs. Q1 $\mathrm{HR} = 65.53$).
  - **Native `PathwayAware_T2DM_DeepSurv` (Off-Mask Weight $= 0.0$):** 5-Fold $C = \mathbf{0.8452}$ ($\Delta C = +0.0209$ vs. `Clinical_Baseline_Cox` $C = 0.8243$, 5-yr $\mathrm{AUROC} = 0.8522$, $\mathrm{IBS} = 0.0211$, Q4 vs. Q1 $\mathrm{HR} = 56.48$); Geographic Leave-Sites-Out $C = \mathbf{0.8419}$; Complete-Case Core ($N = 186,579$) $C = \mathbf{0.8422}$.
- **West Asia — Iran TLGS 10-Year Prospective Cohort (`doi:10.5061/dryad.2517b`, $N = 3,981$, $288$ incident T2D, median $9.4\text{ yr}$ follow-up):**
  - **Zero-Shot US $\rightarrow$ Iran Transfer:** $C = \mathbf{0.7033}$ (10-yr $\mathrm{AUROC} = 0.7614$).
  - **Native `PathwayAware_T2DM_DeepSurv`:** 5-Fold $C = \mathbf{0.6944}$ (vs. `Clinical_Baseline_Cox` $C = 0.6958$, $\Delta C = -0.0014$, 10-yr $\mathrm{AUROC} = 0.7492$, $\mathrm{IBS} = 0.0272$, Q4 vs. Q1 $\mathrm{HR} = 10.34$); Medication-Naive TLGS $C = 0.7010$.
- **North America — US NHANES CDC NCHS Linked 9-Year Prospective Mortality ($N = 16,106$, $1,261$ deaths, $135$ diabetes-attributed; strict OOF on all $3,936$ Discovery-overlapping `SEQN`s):**
  - Frozen non-glycemic `Cardiometabolic_SuperLearner` predicted **Diabetes-Attributed Mortality** with $C = \mathbf{0.8437}$ (Age/Sex-Adjusted $\mathrm{HR/SD} = \mathbf{3.32}$, $p = 1.88 \times 10^{-18}$) and **All-Cause Mortality** with $C = \mathbf{0.7412}$ (Age/Sex-Adjusted $\mathrm{HR/SD} = \mathbf{1.21}$, $p = 1.25 \times 10^{-5}$).

## 5. Manuscript Figure Index (1200 DPI PNG + Vector PDF)
- **Main Figures (`figures/Fig1` to `figures/Fig8`):**
  - `Fig1_Study_Design_Cohort_Replication_and_Orthogonalization.{png,pdf}`: Study design, multi-cycle NHANES inclusion, Gram orthogonalization ($\Omega_k$), and biomarker effect-size replication.
  - `Fig2_MultiArchitecture_Benchmark_ROC_and_PR.{png,pdf}`: Multi-architecture ROC, precision–recall, complex survey-weighted AUROC, and temporal stability across cycles.
  - `Fig3_Inferential_Forest_and_19Strata_Fairness_Audit.{png,pdf}`: Exact DeLong superiority forest plot ($\mathrm{cNRI}$, paired JZS $\mathrm{BF}_{10}$) and 19-strata fairness audit (including food security).
  - `Fig4_Undiagnosed_MedNaive_Conformal_Triage_and_Temporal_Shift.{png,pdf}`: Undiagnosed and medication-naive sensitivity arms, Mondrian split-conformal three-zone triage, temporal PSI covariate shift, and intercept-only recalibration-in-the-large.
  - `Fig5_TriModal_XAI_and_SecondOrder_Epistasis.{png,pdf}`: Exact TreeSHAP beeswarm, tri-modal XAI concordance (TreeSHAP vs. 256-pt BINN-IG vs. GPU permutation), second-order TreeSHAP interaction tensor ($\Phi_{j,m}$), and epistatic synergy plots.
  - `Fig6_Pancreatic_Islet_and_Adipose_Transcriptomics.{png,pdf}`: Human pancreatic islet progression (`GSE164416`), cross-cohort DE replication (`GSE159984` `GPL9115`), pathway dysregulation, and METSIM subcutaneous adipose (`GSE70353`) pathway–trait correlations.
  - `Fig7_Mendelian_Randomization_Causal_Forest_and_MVMR.{png,pdf}`: Two-sample and outlier-trimmed radial IVW MR forest plot, slope/funnel/LOO diagnostics, and 5-exposure MVMR direct causal effects (`GCST006867`).
  - `Fig8_Prospective_CrossAncestry_DeepSurv_and_US_Mortality.{png,pdf}`: Multi-continent prospective $C$-index benchmark and Kaplan–Meier risk quartile trajectories across China 211k, Iran TLGS, and US NHANES 9-year linked mortality.
- **Supplementary Figures (`figures/FigS1` to `figures/FigS4`):**
  - `FigS1_ElasticNet_Stability_Selection_and_1SE_Parsimony.{png,pdf}`: $5,000$-iteration CUDA randomized ElasticNet stability ranking, 1-SE parsimony curve ($K^*_{1\mathrm{SE}} = 9$), and core VIF audit.
  - `FigS2_Calibration_DCA_and_WHO_TPP_Compliance.{png,pdf}`: External P reliability calibration diagrams, decision curve analysis (DCA), net interventions avoided ($\mathrm{NIA}_{100}$), and frozen-threshold WHO TPP compliance.
  - `FigS3_BINN_Pathway_Topology_and_T2D_Phenotypic_Subtypes.{png,pdf}`: Learned 6-pillar BINN and epistatic gate weights, Regime B cluster selection ($K = 3$), cross-cohort subtype centroid replication, and External P phenotypic profiles.
  - `FigS4_RegimeB_Subtypes_Complications_and_WeightTrajectory_Epistasis.{png,pdf}`: Subtype insulin-dependency and CKD enrichment, Pillar 3 $\times$ Pillar 6 weight-trajectory interaction, $2 \times 2$ biological synergy matrix (Rothman $\mathrm{RERI}$), and 6-pillar tri-modal XAI share.

## 6. Verification & Automated Sanity Gate Audit
- **Total Automated Sanity Gates Verified:** $47/47$ PASSED ($0$ failed).

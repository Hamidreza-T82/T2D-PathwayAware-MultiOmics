# Initial Public Release (`v1.0.0`) — Pathway-Aware Multi-Omics & Cross-Continent T2D Modeling

This **Initial Public Release (`v1.0.0`)** accompanies the manuscript **"Pathway-Aware Multi-Omics and Cross-Continent Modeling for Non-Glycemic Type 2 Diabetes Risk Stratification"**. It packages the complete, self-contained five-layer computational pipeline (`GLOBAL_SEED = 2026`; $47/47$ automated verification checks passed), all 12 manuscript figures (`Fig1`–`Fig8` and `FigS1`–`FigS4`, 1200 DPI PNG and vector PDF), all 13 formatted manuscript tables (`Table1`–`Table12` and `TableS1`), structured JSON/TSV outputs, and cryptographic SHA-256 provenance manifests.

## Five-Layer Study Design & Key Validated Results

- **Layers 1 & 2 — Multi-Cycle US NHANES Non-Glycemic Modeling (2011–2023):** Built on non-overlapping Discovery (Cycles G+H+I, $N = 3,944$), locked Pre-Pandemic External P ($N = 1,990$; 46 predictors across 6 biological pillars), Post-Pandemic External L ($N = 1,639$; 39 physically measured overlapping features), and an Arm 6B Native All-Comer fasting suite ($N = 6,997$; T2D vs. Normoglycemic + Prediabetes). `Cardiometabolic_SuperLearner` achieves locked External P **$\mathrm{AUROC} = 0.9403$** (95% CI $0.9304\text{--}0.9497$; complex survey-weighted **$\mathrm{AUROC} = 0.9506$**, 95% CI $0.9383\text{--}0.9629$; $\mathrm{ECE} = 0.0211$), and the six-pillar ontology-constrained `PathwayAware_T2DM_BINN` (15 bilinear epistatic gates, exact zero off-pathway mask weights, demographic residual skip highway) achieves **$\mathrm{AUROC} = 0.9335$** ($0.9229\text{--}0.9435$, $\mathrm{ECE} = 0.0232$).
- **Clinical Screening Baselines & Sensitivity Arms:** On locked External P, `Cardiometabolic_SuperLearner` outperforms the Traditional 4-feature baseline ($\Delta\mathrm{AUROC} = +0.0476$, DeLong $Z = 10.01$, $p = 1.40 \times 10^{-23}$), the **ADA Diabetes Risk Test** ($\mathrm{AUROC} = 0.9018$; $\Delta\mathrm{AUROC} = +0.0385$, $Z = 8.45$, $p = 2.86 \times 10^{-17}$, $\Delta\mathrm{NIA}_{100} = +6.43$ at $p_t = 0.25$), and **Adapted Non-Glycemic FINDRISC** ($\mathrm{AUROC} = 0.8586$; $\Delta\mathrm{AUROC} = +0.0817$, $Z = 12.24$, $p = 1.80 \times 10^{-34}$, $\Delta\mathrm{NIA}_{100} = +14.22$). Native All-Comer training achieves External P All-Comer ($N = 3,858$) **$\mathrm{AUROC} = 0.8781$** with **$\mathrm{ECE} = 0.0268$** (vs. Two-Gate $\mathrm{AUROC} = 0.8673$, $\mathrm{ECE} = 0.1892$, $p = 1.10 \times 10^{-7}$). Signal-preserving Gram-matrix orthogonalization ($\Omega_k$) achieves $91.6\%$ Discovery nuisance $R^2$ attenuation ($0.0360 \rightarrow 0.0030$) with Hedges' $g$ preservation $r = 0.9972$, yielding the highest External P AUROC ($0.9403$), highest worst-stratum AUROC ($0.8665$), and narrowest fairness gap ($0.0883$) across 19 demographic, socioeconomic, and food-security strata.
- **Mondrian Split-Conformal Three-Zone Triage:** Achieves **$94.92\%$** empirical coverage at $\alpha = 0.05$ on External P with $74.5\%$ non-deferred decisions (Rule-Out $\mathrm{NPV} = 0.9693$), and $91.11\%$ coverage at $\alpha = 0.10$ ($89.2\%$ non-deferred, Rule-Out $\mathrm{NPV} = 0.9473$).
- **Layer 3 — Axiomatic Explainability, Subtyping & Multi-Tissue Transcriptomics:** Combines exact TreeSHAP, second-order interaction tensors ($\Phi_{j,m}$), 256-point Gauss–Legendre BINN Path-IG, and $1,000$-replicate GPU permutation importance (TreeSHAP vs. BINN-IG Spearman $\rho = 0.5526$, Pearson $r = 0.7825$). Replicates super-additive $\text{Family History} \times \text{WHtR}$ epistasis on locked External P (joint $\mathrm{OR} = 34.70$, 95% CI $22.23\text{--}54.16$; Rothman $\mathrm{RERI} = +18.98$, 95% CI $+11.69\text{ to }+32.56$) and $K = 3$ reproducible Regime B T2D subtypes (External P centroid replication $r = 0.9581$). Human pancreatic islet RNA-seq (`GSE164416`, $N = 133$, beta-cell identity loss Hedges' $g = -0.897$, $p = 1.76 \times 10^{-4}$; `GSE159984` single-platform `GPL9115`, $N = 85$, $0/8$ housekeeping false positives, cross-cohort $r = 0.4168$, $92.1\%$ FDR-significant concordance, platform-balance Fisher $p = 2.13 \times 10^{-6}$) and METSIM subcutaneous adipose profiling (`GSE70353`, $N = 770$, $46/48$ pathway–trait pairs at $\mathrm{FDR} < 0.05$) validate core pathway dysregulation.
- **Layer 4 — Two-Sample & Multivariable Mendelian Randomization (`GCST006867`, $N = 655,666$):** Five-exposure Sanderson–Windmeijer MVMR across $719$ joint independent IVs establishes direct causal effects of central adiposity ($\mathrm{WHR}\ \mathrm{OR} = \mathbf{2.088}$, 95% CI $1.814\text{--}2.403$, $p = 9.19 \times 10^{-25}$), overall adiposity ($\mathrm{BMI}\ \mathrm{OR} = \mathbf{1.868}$, 95% CI $1.690\text{--}2.064$, $p = 1.78 \times 10^{-34}$), systolic blood pressure ($\mathrm{SBP}\ \mathrm{OR} = \mathbf{1.021}$, $p = 6.54 \times 10^{-10}$), and protective $\mathrm{HDL\text{-}C}$ ($\mathrm{OR} = \mathbf{0.866}$, $p = 2.91 \times 10^{-5}$).
- **Layer 5 — Multi-Continent Prospective Longitudinal Survival ($N = 231,920$):**
  - *East Asia (China Rich Healthcare 15-site cohort, $N = 211,833$, $4,174$ incident T2D):* Zero-Shot US $\rightarrow$ China Harrell's $C = \mathbf{0.8274}$; Native `PathwayAware_T2DM_DeepSurv` 5-fold $C = \mathbf{0.8452}$ ($\Delta C = +0.0209$ vs. `Clinical_Baseline_Cox` $0.8243$), Geographic Leave-Sites-Out $C = \mathbf{0.8419}$.
  - *West Asia (Iran TLGS, $N = 3,981$, $288$ incident T2D, 10-yr):* Zero-Shot US $\rightarrow$ Iran $C = \mathbf{0.7033}$; Native DeepSurv $C = \mathbf{0.6944}$ (vs. `Clinical_Baseline_Cox` $0.6958$).
  - *North America (US NHANES 9-yr Linked Mortality, $N = 16,106$, strict out-of-fold scoring on all $3,936$ Discovery-overlapping `SEQN`s):* Diabetes-Attributed Mortality $C = \mathbf{0.8437}$ (Age/Sex-Adjusted $\mathrm{HR/SD} = \mathbf{3.32}$, $p = 1.88 \times 10^{-18}$); CVD Mortality $C = \mathbf{0.7867}$ ($\mathrm{HR/SD} = \mathbf{1.67}$, $p = 2.20 \times 10^{-10}$); All-Cause Mortality $C = \mathbf{0.7412}$ ($\mathrm{HR/SD} = \mathbf{1.21}$, $p = 1.25 \times 10^{-5}$).

## Benchmark Summary Table

| Study Layer / Cohort | Model / Baseline | Primary Metric | Value (95% CI / Comparison) |
|---|---|---|---:|
| Layer 1–2: External P Locked ($N = 1,990$) | `Cardiometabolic_SuperLearner` | AUROC / Survey-Wt AUROC | **0.9403** ($0.9304\text{--}0.9497$) / **0.9506** |
| Layer 1–2: External P Locked ($N = 1,990$) | `PathwayAware_T2DM_BINN` | AUROC / ECE | **0.9335** ($0.9229\text{--}0.9435$) / **0.0232** |
| Layer 1–2: External P Locked ($N = 1,990$) | `ADA_Diabetes_Risk_Test` / `FINDRISC_NonGlycemic` | AUROC | **0.9018** / **0.8586** |
| Layer 1–2: Post-Pandemic Cycle L ($N = 1,639$) | `SuperLearner_Overlap` / `BINN_Overlap` | AUROC | **0.9228** / **0.9151** |
| Layer 1–2: External P All-Comer ($N = 3,858$) | Native All-Comer SuperLearner | AUROC / ECE | **0.8781** / **0.0268** (vs. Two-Gate $0.8673$ / $0.1892$) |
| Layer 3: Human Islets (`GSE164416` vs. `GSE159984`) | Cross-Cohort DE Replication | Pearson $r$ / Concordance | **0.4168** / **$92.1\%$** ($0/8$ HK FP) |
| Layer 4: 5-Exposure MVMR (`GCST006867`, $719$ IVs) | $\mathrm{WHR}$ / $\mathrm{BMI}$ / $\mathrm{HDL\text{-}C}$ | Direct Causal $\mathrm{OR}$ | **2.088** / **1.868** / **0.866** |
| Layer 5A: China 211k ($N = 211,833$) | `PathwayAware_T2DM_DeepSurv` | 5-Fold $C$ / 5-yr AUROC | **0.8452** ($+0.0209$ vs. Clin Cox) / **0.8522** |
| Layer 5B: Iran TLGS ($N = 3,981$) | Zero-Shot US $\rightarrow$ Iran / Native DeepSurv | 10-yr Harrell's $C$ | **0.7033** / **0.6944** |
| Layer 5C: US Linked Mortality ($N = 16,106$, OOF) | Frozen Non-Glycemic SuperLearner | DM-Mort $C$ / Adj $\mathrm{HR/SD}$ | **0.8437** / **3.32** ($p = 1.88 \times 10^{-18}$) |

## Included Artifacts

- **Pipeline Source ($14$ files):** `run_pipeline.py` and `src/*.py` (`GLOBAL_SEED = 2026`, $47/47$ automated verification checks passed).
- **Manuscript Figures ($24$ files in `figures/`):** Main Figures `Fig1`–`Fig8` and Supplementary Figures `FigS1`–`FigS4` (1200 DPI `.png` + vector `.pdf`).
- **Structured Results & Tables (`results/`):** `results/results.json`, `results/manuscript_values.tsv`, `results/EXECUTIVE_SUMMARY_NOTE.md`, 26 stage summary TSVs, and 13 formatted manuscript tables (`Table1`–`Table12`, `TableS1`, and `All_Manuscript_Tables.md`).
- **Cryptographic Provenance:** `results/artifact_sha256_manifest.tsv` and `data/raw/checksums.json`.

## SHA-256 Verification Quickstart

```bash
# Verify every tracked code, figure, table, result, and documentation file (pure stdlib, < 1s)
python run_pipeline.py --verify-manifest

# Regenerate all 12 manuscript figures (Fig1-Fig8, FigS1-FigS4) from frozen results
python run_pipeline.py --figures-only
```

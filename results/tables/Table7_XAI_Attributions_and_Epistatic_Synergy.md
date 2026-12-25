## Table 7. Tri-Modal Axiomatic Explainable AI Feature Importance (Top 25 Predictors on Locked External P)

| Rank | Feature            | Pillar                    | Mean abs(TreeSHAP) | Mean abs(BINN 256-pt IG) | Perm dAUROC (Mean +/- SD) |
| ---- | ------------------ | ------------------------- | ------------------ | ------------------------ | ------------------------- |
| 1    | Age                | Demographics              | 1.2018             | 0.9179                   | 0.0679 +/- 0.0044         |
| 2    | Family_History_T2D | P3_Familial_Obstetric     | 0.3890             | 0.5599                   | 0.0131 +/- 0.0017         |
| 3    | BMXWAIST           | P1_Central_Adiposity      | 0.2879             | 0.5301                   | 0.0144 +/- 0.0023         |
| 4    | GGT                | P2_Lipids_Hepatic         | 0.2791             | 0.1731                   | 0.0066 +/- 0.0013         |
| 5    | AST_ALT            | P2_Lipids_Hepatic         | 0.2213             | 0.1891                   | 0.0071 +/- 0.0010         |
| 6    | BUN                | P5_Hemodynamic_Renal      | 0.2050             | 0.3909                   | 0.0039 +/- 0.0012         |
| 7    | TG_HDL             | P2_Lipids_Hepatic         | 0.1874             | 0.2321                   | 0.0081 +/- 0.0014         |
| 8    | Gestational_DM     | P3_Familial_Obstetric     | 0.1610             | 0.1686                   | 0.0093 +/- 0.0015         |
| 9    | BRI                | P1_Central_Adiposity      | 0.1560             | 0.3485                   | 0.0018 +/- 0.0010         |
| 10   | LBDLDL             | P2_Lipids_Hepatic         | 0.1420             | 0.1678                   | 0.0032 +/- 0.0008         |
| 11   | Current_Smoker     | P4_Nutrition_Lifestyle    | 0.1354             | 0.2886                   | 0.0006 +/- 0.0004         |
| 12   | AIP                | P2_Lipids_Hepatic         | 0.1283             | 0.2167                   | 0.0040 +/- 0.0009         |
| 13   | SBP                | P5_Hemodynamic_Renal      | 0.1265             | 0.1659                   | 0.0003 +/- 0.0004         |
| 14   | Macrosomia_9lb     | P3_Familial_Obstetric     | 0.1246             | 0.0620                   | -0.0001 +/- 0.0005        |
| 15   | LBXTR              | P2_Lipids_Hepatic         | 0.1215             | 0.0478                   | 0.0002 +/- 0.0003         |
| 16   | Alcohol_Drinks_Wk  | P4_Nutrition_Lifestyle    | 0.1132             | 0.1649                   | 0.0029 +/- 0.0008         |
| 17   | WHtR               | P1_Central_Adiposity      | 0.1100             | 0.4212                   | 0.0020 +/- 0.0010         |
| 18   | Pct_Wt_Change_10yr | P6_WeightTraj_Sleep_Psych | 0.1067             | 0.2169                   | 0.0000 +/- 0.0006         |
| 19   | Max_Lifetime_Wt_kg | P6_WeightTraj_Sleep_Psych | 0.1043             | 0.0942                   | 0.0008 +/- 0.0004         |
| 20   | Creatinine         | P5_Hemodynamic_Renal      | 0.0984             | 0.1702                   | 0.0020 +/- 0.0004         |
| 21   | Sex_Female         | Demographics              | 0.0949             | 0.2086                   | 0.0031 +/- 0.0008         |
| 22   | PctE_Fat           | P4_Nutrition_Lifestyle    | 0.0884             | 0.1054                   | 0.0005 +/- 0.0003         |
| 23   | PP                 | P5_Hemodynamic_Renal      | 0.0863             | 0.1350                   | 0.0009 +/- 0.0004         |
| 24   | PctE_Carb          | P4_Nutrition_Lifestyle    | 0.0812             | 0.2607                   | 0.0020 +/- 0.0008         |
| 25   | Wt_10yr_Ago_kg     | P6_WeightTraj_Sleep_Psych | 0.0741             | 0.1040                   | 0.0007 +/- 0.0006         |

*Exact TreeSHAP additivity error=1.19e-05; Interaction tensor sym_err=0.00e+00, rowsum_err=4.19e-06; 256-pt BINN Path-IG completeness error=2.28e-06. Tri-modal concordance across all 46 features: TreeSHAP vs BINN-IG Pearson r=0.7825 (rho=0.5526), TreeSHAP vs Perm r=0.9704 (rho=0.6063), BINN-IG vs Perm r=0.7651 (rho=0.6704).*

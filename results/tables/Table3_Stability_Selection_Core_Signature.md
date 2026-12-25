## Table 3. 5,000-Iteration CUDA Randomized ElasticNet Stability Selection and 1-SE Multi-Pillar Core Signature (K*_1SE = 9)

| Rank | Feature               | Pathophysiological Pillar | Selection Prob (Pi_j) | Mean Beta | SD Beta | Sign Stability | Locked Core (K*_1SE) | Core VIF |
| ---- | --------------------- | ------------------------- | --------------------- | --------- | ------- | -------------- | -------------------- | -------- |
| 1    | Age                   | Demographics              | 1.0000                | 1.1095    | 0.0625  | 1.0000         | YES                  | 1.36     |
| 2    | GGT                   | P2_Lipids_Hepatic         | 1.0000                | 0.1356    | 0.0210  | 1.0000         | YES                  | 1.17     |
| 3    | Family_History_T2D    | P3_Familial_Obstetric     | 1.0000                | 0.3231    | 0.0503  | 1.0000         | YES                  | 1.07     |
| 4    | Gestational_DM        | P3_Familial_Obstetric     | 1.0000                | 0.1531    | 0.0269  | 1.0000         | YES                  | 1.01     |
| 5    | BUN                   | P5_Hemodynamic_Renal      | 1.0000                | 0.1943    | 0.0261  | 1.0000         | YES                  | 1.23     |
| 6    | AST_ALT               | P2_Lipids_Hepatic         | 0.9918                | -0.0813   | 0.0333  | 0.9918         | YES                  | 1.17     |
| 7    | Wt_10yr_Ago_kg        | P6_WeightTraj_Sleep_Psych | 0.9730                | 0.1085    | 0.0520  | 0.9730         | YES                  | 1.88     |
| 8    | TG_HDL                | P2_Lipids_Hepatic         | 0.9572                | 0.1572    | 0.0783  | 0.9572         | YES                  | 1.23     |
| 9    | BMXWAIST              | P1_Central_Adiposity      | 0.9232                | 0.2201    | 0.1311  | 0.9232         | YES                  | 2.21     |
| 10   | Alcohol_Drinks_Wk     | P4_Nutrition_Lifestyle    | 0.9142                | -0.0435   | 0.0276  | 0.9142         | No                   | --       |
| 11   | SBP                   | P5_Hemodynamic_Renal      | 0.8902                | 0.1297    | 0.0681  | 0.8902         | No                   | --       |
| 12   | BRI                   | P1_Central_Adiposity      | 0.8598                | 0.1761    | 0.1228  | 0.8598         | No                   | --       |
| 13   | AIP                   | P2_Lipids_Hepatic         | 0.8372                | 0.1266    | 0.0969  | 0.8372         | No                   | --       |
| 14   | Wt_Cycling_Ratio      | P6_WeightTraj_Sleep_Psych | 0.8106                | 0.0270    | 0.0229  | 0.8106         | No                   | --       |
| 15   | WHtR                  | P1_Central_Adiposity      | 0.7698                | 0.1584    | 0.1287  | 0.7698         | No                   | --       |
| 16   | PP                    | P5_Hemodynamic_Renal      | 0.7186                | 0.0500    | 0.0485  | 0.7186         | No                   | --       |
| 17   | LBDLDL                | P2_Lipids_Hepatic         | 0.6084                | -0.0244   | 0.0264  | 0.6084         | No                   | --       |
| 18   | ALT                   | P2_Lipids_Hepatic         | 0.5834                | 0.0155    | 0.0192  | 0.5834         | No                   | --       |
| 19   | LBDHDD                | P2_Lipids_Hepatic         | 0.5342                | -0.0244   | 0.0331  | 0.5342         | No                   | --       |
| 20   | Max_Lifetime_Wt_kg    | P6_WeightTraj_Sleep_Psych | 0.5266                | 0.0401    | 0.0528  | 0.5266         | No                   | --       |
| 21   | LBXTC                 | P2_Lipids_Hepatic         | 0.4702                | -0.0171   | 0.0239  | 0.4702         | No                   | --       |
| 22   | PctE_Fat              | P4_Nutrition_Lifestyle    | 0.4596                | 0.0101    | 0.0153  | 0.4596         | No                   | --       |
| 23   | LBXTR                 | P2_Lipids_Hepatic         | 0.4542                | 0.0347    | 0.0534  | 0.4542         | No                   | --       |
| 24   | MAP                   | P5_Hemodynamic_Renal      | 0.3060                | 0.0159    | 0.0305  | 0.3060         | No                   | --       |
| 25   | Macrosomia_9lb        | P3_Familial_Obstetric     | 0.2876                | 0.0044    | 0.0092  | 0.2876         | No                   | --       |
| 26   | BMXBMI                | P1_Central_Adiposity      | 0.2470                | 0.0119    | 0.0274  | 0.2470         | No                   | --       |
| 27   | Albumin               | P5_Hemodynamic_Renal      | 0.1476                | -0.0021   | 0.0069  | 0.1476         | No                   | --       |
| 28   | PctE_Carb             | P4_Nutrition_Lifestyle    | 0.0768                | -0.0009   | 0.0043  | 0.0768         | No                   | --       |
| 29   | Fiber_per_1000kcal    | P4_Nutrition_Lifestyle    | 0.0766                | 0.0007    | 0.0034  | 0.0766         | No                   | --       |
| 30   | Food_Insecurity       | P4_Nutrition_Lifestyle    | 0.0426                | 0.0003    | 0.0021  | 0.0426         | No                   | --       |
| 31   | Non_HDL               | P2_Lipids_Hepatic         | 0.0146                | -0.0003   | 0.0031  | 0.0146         | No                   | --       |
| 32   | SFA_PUFA              | P4_Nutrition_Lifestyle    | 0.0128                | -0.0001   | 0.0011  | 0.0128         | No                   | --       |
| 33   | Current_Smoker        | P4_Nutrition_Lifestyle    | 0.0080                | -0.0001   | 0.0011  | 0.0080         | No                   | --       |
| 34   | AST                   | P2_Lipids_Hepatic         | 0.0070                | 0.0001    | 0.0009  | 0.0070         | No                   | --       |
| 35   | Sex_Female            | Demographics              | 0.0054                | -0.0001   | 0.0018  | 0.0054         | No                   | --       |
| 36   | DBP                   | P5_Hemodynamic_Renal      | 0.0048                | 0.0001    | 0.0016  | 0.0048         | No                   | --       |
| 37   | PHQ9_Score            | P6_WeightTraj_Sleep_Psych | 0.0042                | 0.0000    | 0.0005  | 0.0042         | No                   | --       |
| 38   | Physical_Activity_MET | P4_Nutrition_Lifestyle    | 0.0034                | -0.0001   | 0.0011  | 0.0034         | No                   | --       |
| 39   | Pct_Wt_Change_10yr    | P6_WeightTraj_Sleep_Psych | 0.0034                | -0.0000   | 0.0008  | 0.0034         | No                   | --       |
| 40   | Sleep_Abnormal        | P6_WeightTraj_Sleep_Psych | 0.0030                | 0.0000    | 0.0005  | 0.0030         | No                   | --       |
| 41   | Uric_Acid             | P2_Lipids_Hepatic         | 0.0018                | 0.0000    | 0.0005  | 0.0018         | No                   | --       |
| 42   | Creatinine            | P5_Hemodynamic_Renal      | 0.0004                | 0.0000    | 0.0001  | 0.0004         | No                   | --       |
| 43   | MUFA_SFA              | P4_Nutrition_Lifestyle    | 0.0002                | -0.0000   | 0.0001  | 0.0002         | No                   | --       |
| 44   | Sleep_Hours           | P6_WeightTraj_Sleep_Psych | 0.0002                | 0.0000    | 0.0001  | 0.0002         | No                   | --       |
| 45   | PUFA_SFA              | P4_Nutrition_Lifestyle    | 0.0000                | 0.0000    | 0.0000  | 0.0000         | No                   | --       |
| 46   | Dietary_Sodium        | P4_Nutrition_Lifestyle    | 0.0000                | 0.0000    | 0.0000  | 0.0000         | No                   | --       |

*Computed strictly on Discovery G+H+I (N=3,944, B=5000 stratified 75% subsamples, w_j ~ U(0.55, 1.0)). K*_1SE=9 spans 5/6 biological pillars (CV AUROC=0.9138 vs max K=46 AUROC=0.9171, 1-SE floor=0.9129).*

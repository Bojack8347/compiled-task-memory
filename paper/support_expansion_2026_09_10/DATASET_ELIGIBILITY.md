# Eligibility for extending the training-support intervention

Twenty of the 35 main benchmark datasets support the existing binary four-shard intervention: the original eight and **12 additional datasets**. The remaining 15 comprise seven multiclass targets and eight binary datasets with insufficient rows for four distinct 512-slot initializers after reserving 512 calibration rows. Every eligible dataset has a pure class-zero first shard, exactly one mixed-class shard, and enough non-initializer outgoing rows and class-one donors for both full rounded 1% and 5% doses in all three seeds.

The additional datasets are bank-marketing, churn, coil2000_insurance_policies, credit_card_clients_default, customer_satisfaction_in_airline, heloc, in_vehicle_coupon_recommendation, jm1, kddcup09_appetency, online_shoppers_intention, polish_companies_bankruptcy, and taiwanese_bankruptcy_prediction.

## Fixed scope and eligibility rule

The 35-dataset universe comes from `results/review_revision/matched_context/da511c696d054bb4/protocol.json`. Counts below were reconstructed solely from cached official OpenML target columns and fold-0 split metadata; no performance columns or model outputs were consulted. Use the original TabArena fold-0 split, class-preserving 16,000-row training cap (seed 2027), original global `pd.factorize` label coding, fixed 512-row stratified calibration (seed 2027), and seed-specific class-sorted arrival jitter (seeds 41, 42, 43). The held-out cap uses the original deployment `select_test` rule: at most 2,000 rows, stratified seed 4040 and sorted selected positions. Preprocessing fits calibration rows alone.

Eligibility requires two classes, each of four post-calibration shards at least 512 rows, a pure class-zero first shard, and enough outgoing rows outside its exact 512-row initializer and later-shard class-one donors for both full rounded doses. No threshold, label orientation, shard size, or seed is changed to rescue an excluded task. This preserves the intervention's existing scientific question; multiclass or small-data variants would be separate protocols. Churn (3,333 training rows) and polish_companies_bankruptcy (3,940) qualify under the original four-shard budget; the prospective six-task cohort's metadata prefilter of 4,000 training rows is unnecessary here and would exclude valid benchmark cases.

All 12 additions are benchmark-seen datasets. Their support-intervention outcomes are new, but they must not be called untouched tasks or pooled with the separately designed prospective six-task replication. The original eight remain fixed historical results, subject to verified preprocessing/partition compatibility before a combined 20-task summary.

## Complete inclusion/exclusion ledger

Training counts include the 512 calibration rows. Test counts are official fold-0 sizes before the 2,000-row cap. Minimum shard size is the smallest of the four equal-as-possible partitions. Donor and dose columns apply only to eligible binary tasks; they are identical across the three seeds in this inventory.

| Dataset | OpenML ID | Classes | Training | Test | Minimum shard | Non-initializer first-shard rows | Class-one donors | 1% / 5% swaps | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| APSFailure | 46908 | 2 | 16,000 | 25,334 | 3872 | 3360 | 280 | 39 / 194 | Already studied (original eight) |
| Amazon_employee_access | 46905 | 2 | 16,000 | 10,923 | 3872 | 3360 | 896 | 39 / 194 | Already studied (original eight) |
| Bank_Customer_Churn | 46911 | 2 | 6,666 | 3,334 | 1538 | 1027 | 1254 | 15 / 77 | Already studied (original eight) |
| Bioresponse | 46912 | 2 | 2,500 | 1,251 | 497 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| Diabetes130US | 46922 | 2 | 16,000 | 23,840 | 3872 | 3360 | 1363 | 39 / 194 | Already studied (original eight) |
| E-CommereShippingData | 46924 | 2 | 7,332 | 3,667 | 1705 | 1193 | 4069 | 17 / 85 | Already studied (original eight) |
| Fitness_Club | 46927 | 2 | 1,000 | 500 | 122 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| GiveMeSomeCredit | 46929 | 2 | 16,000 | 50,000 | 3872 | 3360 | 1035 | 39 / 194 | Already studied (original eight) |
| HR_Analytics_Job_Change_of_Data_Scientis | 46935 | 2 | 12,772 | 6,386 | 3065 | 2553 | 3057 | 31 / 153 | Already studied (original eight) |
| Is-this-a-good-customer | 46938 | 2 | 1,148 | 575 | 159 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| MIC | 46980 | 8 | 1,132 | 567 | 155 | — | — | — | Excluded: multiclass target |
| Marketing_Campaign | 46940 | 2 | 1,493 | 747 | 245 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| NATICUSdroid | 46969 | 2 | 4,994 | 2,497 | 1120 | 609 | 2911 | 11 / 56 | Already studied (original eight) |
| SDSS17 | 46955 | 3 | 16,000 | 26,018 | 3872 | — | — | — | Excluded: multiclass target |
| bank-marketing | 46910 | 2 | 16,000 | 15,071 | 3872 | 3360 | 1812 | 39 / 194 | Include in expansion |
| churn | 46915 | 2 | 3,333 | 1,667 | 705 | 194 | 399 | 7 / 35 | Include in expansion |
| coil2000_insurance_policies | 46916 | 2 | 6,548 | 3,274 | 1509 | 997 | 360 | 15 / 75 | Include in expansion |
| credit-g | 46918 | 2 | 666 | 334 | 38 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| credit_card_clients_default | 46919 | 2 | 16,000 | 10,000 | 3872 | 3360 | 3426 | 39 / 194 | Include in expansion |
| customer_satisfaction_in_airline | 46920 | 2 | 16,000 | 43,294 | 3872 | 3360 | 8477 | 39 / 194 | Include in expansion |
| hazelnut-spread-contaminant-detection | 46930 | 2 | 1,600 | 800 | 272 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| heloc | 46932 | 2 | 6,972 | 3,487 | 1615 | 1103 | 3088 | 16 / 81 | Include in expansion |
| hiva_agnostic | 46933 | 3 | 2,563 | 1,282 | 512 | — | — | — | Excluded: multiclass target |
| in_vehicle_coupon_recommendation | 46937 | 2 | 8,456 | 4,228 | 1986 | 1474 | 3429 | 20 / 99 | Include in expansion |
| jm1 | 46979 | 2 | 7,256 | 3,629 | 1686 | 1174 | 1305 | 17 / 84 | Include in expansion |
| kddcup09_appetency | 46939 | 2 | 16,000 | 16,667 | 3872 | 3360 | 276 | 39 / 194 | Include in expansion |
| maternal_health_risk | 46941 | 3 | 676 | 338 | 41 | — | — | — | Excluded: multiclass target |
| online_shoppers_intention | 46947 | 2 | 8,220 | 4,110 | 1927 | 1415 | 1193 | 19 / 96 | Include in expansion |
| polish_companies_bankruptcy | 46950 | 2 | 3,940 | 1,970 | 857 | 345 | 238 | 9 / 43 | Include in expansion |
| qsar-biodeg | 46952 | 2 | 702 | 352 | 47 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| seismic-bumps | 46956 | 2 | 1,722 | 862 | 302 | — | — | — | Excluded: fewer than 512 rows per shard after calibration |
| splice | 46958 | 3 | 2,126 | 1,064 | 403 | — | — | — | Excluded: multiclass target |
| students_dropout_and_academic_success | 46960 | 3 | 2,949 | 1,475 | 609 | — | — | — | Excluded: multiclass target |
| taiwanese_bankruptcy_prediction | 46962 | 2 | 4,546 | 2,273 | 1008 | 497 | 130 | 10 / 50 | Include in expansion |
| website_phishing | 46963 | 3 | 902 | 451 | 97 | — | — | — | Excluded: multiclass target |

The smallest newly included first shard is churn: 706 rows, with 194 outgoing rows outside initialization and 399 available class-one donors; its requested doses are seven and 35 rows. Thus the inclusion boundary is checked against actual resources rather than dataset size alone. The original eight total 24 conditions; the additions total 36 conditions and 144 fits for the four original arms. The six-task prospective study remains separate.

Source protocol files reviewed: `benchmark_deployment_revision.py`, `benchmark_encoded_selection_revision.py`, `paper/failure_mechanism_2026_09_09/coverage_intervention.py`, its locked protocol, and `paper/revision_mechanism_2026_09_09/CONFIRMATION_PROTOCOL.md`. No training was launched for this eligibility assessment.

## Preparation completion and compatibility

CPU preparation subsequently completed all 36 added conditions and 144 four-arm numeric fixtures without training or model inference. `results/review_revision/support_expansion/prepared/completion.json` has SHA256 `0d85a749685d890b4ed06b0aebf71bada0e08ecf4a164624ef5d5497df56df83`. The machine-readable full-35 ledger is `results/review_revision/support_expansion/eligibility_manifest.json`, SHA256 `749fb92656d8cb4eff84145388aa32d301e88ddd0ed7628153aa951cd70f4f3a`.

The raw-source reconstruction was also checked against the original eight saved fixtures, without modifying those fixtures or rerunning their fits. All 480 comparisons across 24 old conditions matched exactly, including normalized test/shard features, labels, source positions, calibration positions, and initialization indices. The certificate is `results/review_revision/support_expansion/old_eight_compatibility.json`, SHA256 `5f9d1cf445c30c667b1a164b584f754b5417213fbfafa53508943358a81ab955`. This supports compatibility of the data transformation and partition protocol; independent auditing of new fits and pooled statistics remains separate.

Reproduce preparation from the workspace root with `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 .venv/bin/python paper/support_expansion_2026_09_10/prepare_expansion.py prepare`. Official cached Parquet/XML/ARFF files are read directly, with source hashes recorded; no unrestricted pickle is loaded. A preflight correction to preserve original per-shard normalization call boundaries was made before fixture generation; the initial metadata-only inventory/source and correction note are preserved, with no change to the cohort decisions.

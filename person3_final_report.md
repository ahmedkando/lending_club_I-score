# An Interpretable Statistical Framework for Credit Risk Prediction and Credit Score Construction Using Lending Club Data

**Person 3 Deliverable — Data Audit, Exploratory Data Analysis, Egyptian i-Score Mapping, Temporal Cohort Analysis & Research Documentation**  
**Author:** Abdallah (Person 3)  
**Scope:** Non-WOE Exploratory Analysis, Feature Governance, Cohort Monitoring & Research Synthesis  
**Governance Compliance:** Strict WOE exclusion (all `*woe*` files skipped); zero data leakage (all EDA statistics computed exclusively on the chronological Training set).

---

## 1. Project Overview & Objective

### 1.1 Research Objective
Consumer credit underwriting requires predictive models that are not only statistically accurate out-of-time, but also **transparent, monotonic, auditable, and explainable** to credit committees, regulators, and borrowers. This project develops an interpretable statistical credit risk prediction framework and Points-to-Double-the-Odds (PDO) credit scorecard using mature retail loan records from **Lending Club** (`2012-08` through `2015-12`, $N = 570{,}329$ loans).

### 1.2 Relationship to the Egyptian Credit Bureau (i-Score)
Our feature taxonomy and conceptual scorecard design are **inspired by the publicly reported five-factor framework of the Egyptian Credit Bureau (i-Score)**—namely Payment History (~35%), Amounts Owed / Utilization (~30%), Length of Credit History (~15%), New Credit (~10%), and Credit Mix (~10%).

> **Explicit Scope Disclaimer:** This project constructs an **independent, academic, i-Score-inspired statistical scorecard** trained on publicly available US peer-to-peer lending data (Lending Club). We are **not** reverse-engineering, calibrating to, or reproducing the proprietary Egyptian i-Score algorithm, weights, bureau schemas, or Egyptian borrower population.

### 1.3 Data Governance & Leakage Prevention Protocol
To guarantee rigorous out-of-time validity and clean team separation of responsibilities:
1. **Strict WOE Exclusion:** Only raw/prepared non-WOE split exports (`exports/train.csv`, `exports/validation.csv`, `exports/test.csv`) were read. All WOE-transformed files (`exports/train_woe.csv`, `exports/validation_woe.csv`, `exports/test_woe.csv`) were explicitly detected and skipped without being read or modified.
2. **Read-Only Source Preservation:** No files inside `exports/` were altered. All Person 3 artifacts were written cleanly to `eda_outputs/tables/`, `eda_outputs/figures/`, `notebooks/`, and `reports/`.
3. **Training-Only EDA Discipline:** All missingness diagnostics, descriptive quantiles, distributional histograms, correlation matrices, and binned default-rate profiles were computed **strictly on the Training set** (`exports/train.csv`, `2012-08` to `2013-12`, $n = 125{,}144$).
4. **Authorized Multi-Split Scope:** `Train`, `Validation`, and `Test` were combined **exclusively** for (a) the chronological Split Summary and (b) the Temporal Origination Cohort Analysis.
5. **Workspace Audit Note:** No `.rar` archive or external `artifacts/` directory (e.g., Person 1's raw `feature_dictionary` or `loan_status` breakdown table) was present inside the `math` workspace. Accordingly, the enriched feature dictionary audit (`eda_outputs/tables/feature_dictionary_audited.csv`), data quality audit (`eda_outputs/tables/data_quality_train.csv`), and chronological split manifest (`eda_outputs/tables/split_summary.csv`) were computed directly from the non-WOE export datasets.

---

## 2. Theoretical Framework & Egyptian i-Score 5-Factor Mapping

All 30 columns present across `train.csv`, `validation.csv`, and `test.csv` passed structural validation: identical schema across splits, zero duplicate `row_id`s, zero cross-split `row_id` overlap, and a clean binary target (`target` $\in \{0, 1\}$). The 27 predictive features map comprehensively across all five publicly reported i-Score conceptual pillars plus four supplementary borrower capacity/stability attributes.

### Table 1: Egyptian i-Score 5-Factor Mapping & Training Set Feature Audit (`n = 125,144`)

| i-Score Pillar | Publicly Reported Weight | Mapped Lending Club Predictors (27 Total) | Count | Train Missingness Range | Expected Risk Direction |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **1. Payment History** | **~35%** | `delinq_2yrs`, `mths_since_last_delinq`, `pub_rec`, `pub_rec_bankruptcies`, `num_tl_90g_dpd_24m` | 5 | 0.00% – 55.76% | More delinquencies / bankruptcies / recent adverse marks → Higher risk |
| **2. Amounts Owed / Utilization** | **~30%** | `revol_bal`, `revol_util`, `dti`, `tot_cur_bal`, `total_bal_ex_mort`, `bc_util` | 6 | 0.00% – 3.04% | Higher utilization (`revol_util`, `bc_util`) & `dti` → Higher risk |
| **3. Length of Credit History** | **~15%** | `credit_history_months`, `mo_sin_old_rev_tl_op`, `mo_sin_old_il_acct` | 3 | 0.00% – 7.34% | Longer seasoned credit history → Lower risk |
| **4. New Credit** | **~10%** | `inq_last_6mths`, `acc_open_past_24mths`, `num_tl_op_past_12m`, `mths_since_recent_inq` | 4 | 0.00% – 11.48% | More recent inquiries / newly opened accounts → Higher risk |
| **5. Credit Mix** | **~10%** | `open_acc`, `total_acc`, `num_il_tl`, `num_rev_accts`, `mort_acc` | 5 | 0.00% – 3.04% | Secured mortgage tradelines (`mort_acc`) & balanced mix → Lower risk |
| **Supplementary (Capacity & Stability)** | *Contextual* | `annual_inc`, `emp_length_years`, `home_ownership`, `verification_status` | 4 | 0.00% – 4.83% | Higher income & mortgage ownership → Lower risk; missing `emp_length_years` → Higher risk |

*Full feature-level audit (dtype, non-null counts, missing %, unique counts, min/median/max/mean/std, and rationale) is saved in [`eda_outputs/tables/feature_dictionary_audited.csv`](../eda_outputs/tables/feature_dictionary_audited.csv).*

---

## 3. Comprehensive Exploratory Data Analysis Findings

### 3.1 Chronological Split Summary & Target Balance

The dataset follows a strict **out-of-time** chronological partition across 41 consecutive origination months (`2012-08` through `2015-12`, total $N = 570{,}329$ mature loans, $79{,}955$ defaults, overall eventual default rate $14.02\%$):

| Split | Origination Window | Months | Loans (`n_loans`) | Portfolio Share | Defaults (`n_defaults`) | Non-Defaults | Eventual Default Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `2012-08-01` to `2013-12-01` | 17 | 125,144 | 21.94% | 15,634 | 109,510 | **12.49%** |
| **Validation** | `2014-01-01` to `2014-12-01` | 12 | 162,570 | 28.50% | 22,315 | 140,255 | **13.73%** |
| **Test** | `2015-01-01` to `2015-12-01` | 12 | 282,615 | 49.55% | 42,006 | 240,609 | **14.86%** |
| **Total** | **`2012-08-01` to `2015-12-01`** | **41** | **570,329** | **100.00%** | **79,955** | **490,374** | **14.02%** |

Key observation: Not only did Lending Club's origination volume expand rapidly across splits (Test holds nearly half of all loans despite spanning only 12 months), but the **eventual mature default rate rose steadily by +2.37 percentage points** from Train (**12.49%**) to Validation (**13.73%**) to Test (**14.86%**). This out-of-time prior shift is a critical warning for downstream calibration and Population Stability Index (PSI) monitoring.

![Chronological Split Summary](../eda_outputs/figures/01_split_summary.png)

Because raw `loan_status` strings were pre-filtered into the binary mature-loan indicator `target` prior to export, Figure 2 documents the Training set terminal outcome balance: **109,510 Fully Paid (87.51%)** vs. **15,634 Default / Charged Off (12.49%)**—a moderately imbalanced ~7:1 ratio well suited for standard logistic regression without aggressive synthetic oversampling (which would distort calibrated PDs).

![Terminal Outcome Distribution (Train)](../eda_outputs/figures/02_terminal_outcome_distribution.png)

---

### 3.2 Missingness Patterns & Structural Data Quality (Training Set Only)

Across the 27 predictors in Train (`n = 125,144`), **15 predictors have 0.00% missingness** and **12 predictors exhibit missing values**, which fall into three distinct mechanisms:

| Feature | Missing Count | Missing % | Mechanism / Domain Interpretation |
| :--- | :---: | :---: | :--- |
| `mths_since_last_delinq` | 69,782 | **55.76%** | **Structural MNAR:** Borrower has no recorded delinquency on file. |
| `mths_since_recent_inq` | 14,370 | **11.48%** | **Structural MNAR:** Borrower has no credit inquiry within the bureau lookback window. |
| `mo_sin_old_il_acct` | 9,182 | **7.34%** | **Structural MNAR:** Borrower has no bank installment tradelines on file. |
| `emp_length_years` | 6,049 | **4.83%** | **Informative MNAR:** Unreported employment length (retired, self-employed, or unemployed) — exhibits a **17.95% default rate** (+5.46 pp above Train average). |
| `mo_sin_old_rev_tl_op` | 3,803 | **3.04%** | **Bureau-Rollout Cutoff:** 3,802 rows match the synchronized August 2012 bureau-schema launch (+1 isolated record). |
| `num_tl_90g_dpd_24m`, `tot_cur_bal`, `num_tl_op_past_12m`, `num_il_tl`, `num_rev_accts` | 3,802 each | **3.04%** | **Bureau-Rollout Cutoff:** 3,742 rows (98.42%) occur in `2012-08`, 59 (1.55%) in `2012-09`, and 1 (0.03%) in `2012-12`, reflecting when Lending Club began ingesting expanded TransUnion bureau attributes. |
| `bc_util` | 1,110 | **0.89%** | **Structural:** No open bankcard tradeline or zero bankcard credit limit. |
| `revol_util` | 74 | **0.06%** | **Structural:** Zero total revolving credit limit (default rate = 8.11%). |

**Modeling Recommendation:** Because missingness in `mths_since_last_delinq`, `mths_since_recent_inq`, `mo_sin_old_il_acct`, and especially `emp_length_years` carries genuine economic signal, Person 1/Person 2 should **preserve missing values as dedicated WOE bins** rather than applying naive mean or median imputation.

![Missing Values by Feature (Train)](../eda_outputs/figures/03_missing_values_train.png)

---

### 3.3 Descriptive Quantiles & Core Financial Distributions (Training Set Only)

Full summary statistics with extreme quantiles (`p01`, `p05`, `p25`, `p50`, `p75`, `p95`, `p99`) are archived in [`eda_outputs/tables/descriptive_stats_train.csv`](../eda_outputs/tables/descriptive_stats_train.csv). Key highlights on Train (`n = 125,144`):

| Predictor | Median (`p50`) | Mean | IQR (`p25` – `p75`) | 99th Percentile (`p99`) | Max | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `annual_inc` (USD) | \$60,000 | \$70,420 | \$43,000 – \$85,000 | \$230,000 | \$7,141,778 | **+36.86** |
| `dti` (%) | 16.51% | 16.91% | 11.06% – 22.52% | 33.70% | 34.99% | +0.17 |
| `revol_util` (%) | 59.20% | 57.61% | 41.60% – 75.50% | 97.10% | 140.40% | -0.33 |
| `bc_util` (%) | 71.30% | 66.25% | 48.50% – 88.50% | 101.10% | 339.60% | -0.65 |
| `revol_bal` (USD) | \$11,509 | \$15,503 | \$6,704 – \$19,263 | \$74,570 | \$2,568,995 | **+32.74** |
| `credit_history_months` | 169 mos (14.1 yrs) | 185.7 mos | 128 – 228 mos | 457 mos | 750 mos | +1.11 |
| `tot_cur_bal` (USD) | \$63,591 | \$126,871 | \$23,868 – \$191,956 | \$628,523 | \$8,000,078 | +4.13 |

Notice that `dti` is cleanly bounded below **35.0%** (reflecting Lending Club's 2012–2013 underwriting policy cap), whereas `annual_inc` (skewness `+36.86`) and `revol_bal` (skewness `+32.74`) display heavy right tails. In raw linear models, such extreme outliers would exert high leverage; WOE binning or winsorization naturally neutralizes this instability.

![Key Numeric Predictor Distributions (Train, Clipped at p99)](../eda_outputs/figures/04_numeric_distributions_train.png)

---

### 3.4 Correlation Structure & Multicollinearity Diagnostics (Training Set Only)

The lower-triangle Pearson correlation heatmap across all 25 numeric predictors (`eda_outputs/tables/correlation_matrix_train.csv`) reveals **15 predictor pairs with $|r| \ge 0.50$**, including **5 strongly collinear pairs ($|r| > 0.70$)** concentrated *within* the same i-Score pillars:

| Rank | Feature 1 | Feature 2 | Pearson $r$ | Shared i-Score Pillar | Scorecard Implication |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | `credit_history_months` | `mo_sin_old_rev_tl_op` | **+0.9259** | Length of Credit History | Near-collinear; retain stronger IV feature to avoid VIF inflation. |
| 2 | `revol_util` | `bc_util` | **+0.8348** | Amounts Owed / Utilization | Both capture revolving credit utilization; check VIF jointly. |
| 3 | `total_acc` | `num_rev_accts` | **+0.7690** | Credit Mix | Revolving accounts represent the largest share of total accounts. |
| 4 | `pub_rec` | `pub_rec_bankruptcies` | **+0.7424** | Payment History | Bankruptcies are a major subset of public records. |
| 5 | `acc_open_past_24mths` | `num_tl_op_past_12m` | **+0.7086** | New Credit | Nested time windows (12m inside 24m). |
| 6 | `inq_last_6mths` | `mths_since_recent_inq` | **-0.6807** | New Credit | Mechanically inverse: more recent inquiries imply fewer months elapsed. |
| 7 | `total_acc` | `num_il_tl` | **+0.6700** | Credit Mix | Installment lines contribute directly to total tradelines. |
| 8 | `open_acc` | `total_acc` | **+0.6669** | Credit Mix | Active lines track cumulative historical lines. |
| 9 | `delinq_2yrs` | `num_tl_90g_dpd_24m` | **+0.6211** | Payment History | 90+ DPD accounts are a severe subset of 30+ DPD delinquencies. |

At the univariate linear level, the strongest positive correlations with `target` in Train are `acc_open_past_24mths` ($r = +0.0729$), `num_tl_op_past_12m` ($r = +0.0718$), `dti` ($r = +0.0706$), `bc_util` ($r = +0.0568$), `inq_last_6mths` ($r = +0.0545$), and `revol_util` ($r = +0.0506$), while the strongest negative (protective) correlations are `tot_cur_bal` ($r = -0.0721$, mortgage-driven), `annual_inc` ($r = -0.0636$), `mort_acc` ($r = -0.0616$), `mo_sin_old_rev_tl_op` ($r = -0.0500$), and `mths_since_recent_inq` ($r = -0.0475$).

![Lower-Triangle Correlation Heatmap (Train)](../eda_outputs/figures/05_correlation_heatmap_train.png)

---

### 3.5 Risk Monotonicity Across DTI, Utilization & Key i-Score Categories (Training Set Only)

Binned risk tables across all analyzed variables are saved in [`eda_outputs/tables/default_rate_by_category_train.csv`](../eda_outputs/tables/default_rate_by_category_train.csv). Relative to the Training portfolio baseline of **12.49%**, the empirical risk gradients validate core credit risk theory:

1. **Revolving Utilization (`revol_util` — Amounts Owed / Utilization):** **Strictly monotonic** across all 6 populated bins, climbing more than **2.09×** from **8.12%** (`0–20%`, $n=8{,}095$) to **10.95%** (`20–40%`), **12.14%** (`40–60%`), **13.35%** (`60–80%`), **14.52%** (`80–100%`), and **16.96%** (`>100%`, $n=171$).

![Default Rate by Revolving Utilization (Train)](../eda_outputs/figures/06_default_rate_revol_util.png)

2. **Debt-to-Income Ratio (`dti` — Amounts Owed / Utilization):** **Strictly monotonic** across all 6 bins, rising **+6.98 percentage points** (+73% relative increase) from **9.56%** (`0–10%`, $n=25{,}891$) to **10.78%** (`10–15%`), **12.62%** (`15–20%`), **14.28%** (`20–25%`), **16.20%** (`25–30%`), and **16.54%** (`30%+`, $n=6{,}384$).

![Default Rate by DTI (Train)](../eda_outputs/figures/07_default_rate_dti.png)

3. **Recent Hard Credit Inquiries (`inq_last_6mths` — New Credit):** **Strictly monotonic**, jumping from **10.92%** for borrowers with `0` inquiries ($n=64{,}765$, 51.8% of Train) to **13.09%** (`1`), **15.38%** (`2`), **16.19%** (`3`), and **16.43%** (`4+`, $n=2{,}209$).

![Default Rate by Hard Inquiries in Past 6 Months (Train)](../eda_outputs/figures/08_default_rate_inq_last_6mths.png)

4. **Delinquencies in Past 2 Years (`delinq_2yrs` — Payment History):** Exhibits a subtle **approval-sample selection (reject-inference) effect**: `0` delinquencies (**12.52%**, 83.6% of Train), `1` delinquency (**12.10%**), `2` delinquencies (**12.58%**), and `3+` delinquencies (**13.74%**). Because Lending Club's credit policy pre-screened out severely subprime applicants (minimum FICO threshold $\ge 660$), borrowers who still qualified despite a single minor past delinquency frequently possessed compensating financial strengths (e.g., higher income or mortgage equity), whereas repeated delinquencies (`3+`) clearly elevate default risk.

![Default Rate by Delinquencies in Past 2 Years (Train)](../eda_outputs/figures/09_default_rate_delinq_2yrs.png)

5. **Annual Income (`annual_inc` — Supplementary):** Sharp inverse gradient from **17.52%** (`<$40k`, $n=27{,}597$) down to **13.64%** (`$40k–$60k`), **11.05%** (`$60k–$80k`), **8.83%** (`$80k–$100k`), **7.86%** (`$100k–$150k`), and **8.24%** (`$150k+`) — over **2.2× higher risk** in the lowest income tier than in `$100k–$150k`.

![Default Rate by Annual Income (Train)](../eda_outputs/figures/10_default_rate_annual_inc.png)

6. **Length of Credit History (`credit_history_months` — Length of Credit History):** **Strictly monotonic** risk reduction with credit seasoning, declining **-5.08 percentage points** from **15.58%** (`<8 yrs`, $n=15{,}928$) down to **13.50%** (`8–12 yrs`), **12.60%** (`12–16 yrs`), **11.11%** (`16–20 yrs`), **10.66%** (`20–25 yrs`), and **10.49%** (`25+ yrs`, $n=12{,}915$).

![Default Rate by Credit History Length (Train)](../eda_outputs/figures/11_default_rate_credit_history_months.png)

7. **Employment Length (`emp_length_years` — Supplementary):** Reported employment tenures show a modest decline from **12.92%** (`<1 yr`) to **11.31%** (`10+ yrs`), while **`Missing` employment length jumps to 17.95%** ($n=6{,}049$, 4.83% of Train)—the single highest default rate among all observed `emp_length_years` groups, confirming strong informative missingness.

![Default Rate by Employment Length (Train)](../eda_outputs/figures/12_default_rate_emp_length_years.png)

8. **Home Ownership (`home_ownership` — Supplementary) & Credit Mix (`mort_acc`):** Clear asset-backing gradient: `MORTGAGE` (**10.41%**, $n=61{,}589$) < `OWN` (**12.99%**, $n=10{,}770$) < `RENT` (**14.82%**, $n=52{,}710$) < `OTHER` (**17.33%**, $n=75$). Consistently, `mort_acc` decreases monotonically from **14.93%** (`0` mortgage accounts) down to **8.94%** (`5+` mortgage accounts). Meanwhile, `verification_status` reflects selective underwriting verification: `Not Verified` (**12.01%**) < `Source Verified` (**12.35%**) < `Verified` (**13.06%**).

![Default Rate by Home Ownership (Train)](../eda_outputs/figures/13_default_rate_home_ownership.png)

---

## 4. Temporal Origination Cohort Analysis

> **Methodological Clarification:** Origination cohort analysis groups loans by their **funding/origination period** (`issue_d`). Therefore, the reported default rate represents the **eventual terminal default rate of that mature origination vintage** (the fraction of loans originated in that month/quarter that ultimately defaulted over their full life). It does **not** represent calendar-month defaults occurring across older active vintages.

### 4.1 Monthly & Quarterly Vintage Dynamics (`2012-08` to `2015-12`)

Full cohort tables are saved in [`eda_outputs/tables/cohort_monthly.csv`](../eda_outputs/tables/cohort_monthly.csv) (41 months) and [`eda_outputs/tables/cohort_quarterly.csv`](../eda_outputs/tables/cohort_quarterly.csv) (14 quarters):

| Quarter | Split | Originated Loans (`n_loans`) | Eventual Defaults (`n_defaults`) | Eventual Mature Default Rate |
| :---: | :---: | :---: | :---: | :---: |
| `2012Q3` *(Aug–Sep)* | Train | 9,541 | 1,307 | 13.70% |
| `2012Q4` | Train | 15,181 | 1,949 | 12.84% |
| `2013Q1` | Train | 17,988 | 2,264 | 12.59% |
| `2013Q2` | Train | 23,136 | 2,970 | 12.84% |
| `2013Q3` | Train | 27,318 | 3,336 | 12.21% |
| `2013Q4` | Train | 31,980 | 3,808 | **11.91%** *(Quarterly Trough)* |
| `2014Q1` | Validation | 34,074 | 4,384 | 12.87% |
| `2014Q2` | Validation | 37,881 | 5,131 | 13.55% |
| `2014Q3` | Validation | 40,595 | 5,533 | 13.63% |
| `2014Q4` | Validation | 50,020 | 7,267 | 14.53% |
| `2015Q1` | Test | 56,568 | 8,391 | 14.83% |
| `2015Q2` | Test | 64,222 | 9,878 | **15.38%** *(Quarterly Peak)* |
| `2015Q3` | Test | 73,558 | 10,723 | 14.58% |
| `2015Q4` | Test | 88,267 | 13,014 | 14.74% |

**Key Temporal Insights:**
1. **Rapid Platform Scaling:** Monthly mature origination volume increased **7.4×** from its minimum in **`2012-08` (4,461 loans)** to its peak in **`2015-10` (33,115 loans)**, while quarterly volume scaled from **9,541** (`2012Q3`) to **88,267** (`2015Q4`). Notice also distinct late-2014 monthly volume spikes (`2014-07`: 19,930; `2014-10`: 26,645) and dips (`2014-09`: 7,414; `2014-12`: 6,851) associated with institutional funding waves and Lending Club's December 2014 IPO period.
2. **Vintage Quality Drift:** Eventual default rates improved gradually across 2012–2013, hitting a monthly low of **11.79% in `2013-12`** ($n=11{,}089$, quarterly low **11.91% in `2013Q4`**). Starting in `2014Q1` (Validation), default rates climbed monotonically across every quarter of 2014 and into `2015Q2`, peaking at **15.54% in `2015-04`** ($n=23{,}619$, quarterly peak **15.38% in `2015Q2`**) before stabilizing near **14.6%–15.5%** in late 2015.
3. **Implication for Model Governance:** Because Train ends right at the cycle trough (`2013-12`: 11.79%) while Validation (13.73%) and Test (14.86%) experience higher baseline default incidence, an uncalibrated model trained on 2012–2013 may systematically **under-predict mean PD** on 2015 Test cohorts even if its rank-ordering (AUC / KS / Gini) remains strong. Our `build_cohort_table` and `plot_cohort_trends` functions are pre-built to accept `avg_pred_pd` and `avg_credit_score` columns so Person 2 can directly overlay predicted vs. realized vintage PDs and score stability.

![Monthly Origination Cohort Trends](../eda_outputs/figures/14_cohort_monthly_trends.png)

![Quarterly Origination Cohort Trends](../eda_outputs/figures/15_cohort_quarterly_trends.png)

---

## 5. Literature Review & References

1. **Dastile, X., Celik, T., & Potsane, M. (2020).** *Statistical and Machine Learning Models in Credit Scoring: A Systematic Literature Survey.* Applied Soft Computing, 91, 106263.
   - *Relevance:* Synthesizes 74 credit scoring studies across statistical models (Logistic Regression, Discriminant Analysis) and machine learning ensembles (Random Forests, Gradient Boosting, Neural Networks). Highlights that while ensembles can yield marginal AUC gains on complex datasets, **Logistic Regression paired with Weight of Evidence (WOE) binning remains the dominant industry and regulatory benchmark** due to monotonicity, additive transparency, and ease of reason-code generation—directly motivating our interpretable statistical scorecard design.
2. **World Bank Group (2019).** *Credit Scoring Approaches Guidelines.* Finance, Competitiveness & Innovation Global Practice, World Bank, Washington, DC.
   - *Relevance:* Provides international best-practice guidance on credit bureau governance, data quality auditing, out-of-time validation, default definition (90+ DPD / Charge-Off), reject-inference awareness, and scorecard monitoring metrics (KS, Gini/AUC, PSI, and vintage cohort tracking).
3. **Siddiqi, N. (2017).** *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards* (2nd ed.). John Wiley & Sons.
   - *Relevance:* Standard methodological reference for WOE/Information Value (IV) variable screening, monotonic coarse classing, handling missing values as informative bins, and translating logistic log-odds into an additive Points-to-Double-the-Odds (PDO) credit scorecard.
4. **Thomas, L., Crook, J., & Edelman, D. (2017).** *Credit Scoring and Its Applications* (2nd ed.). SIAM.
   - *Relevance:* Establishes mathematical foundations for probability-of-default modeling, calibration drift across economic cycles, and survival/vintage cohort effects in consumer lending.
5. **Lending Club Loan Data Variable Dictionary.**
   - *Relevance:* Authoritative schema documentation defining all borrower-reported and credit-bureau attributes (`dti`, `revol_util`, `bc_util`, `delinq_2yrs`, `pub_rec`, `inq_last_6mths`, `mo_sin_old_*`, `tot_cur_bal`, etc.) used in the prepared datasets.
6. **Egyptian Credit Bureau (i-Score) Publicly Reported 5-Factor Credit Score Framework.**
   - *Relevance:* Publicly disclosed conceptual weighting of consumer creditworthiness factors in Egypt—Payment History (~35%), Amounts Owed / Utilization (~30%), Length of Credit History (~15%), New Credit (~10%), and Credit Mix (~10%)—used solely as an interpretable domain taxonomy for organizing and auditing our Lending Club predictors.

---

## 6. Model & Data Limitations

1. **Population & Institutional Transferability (US P2P vs. Egyptian Credit Bureau):** Lending Club borrowers are US consumers applying for unsecured online installment loans under US bureau rules (TransUnion/FICO). Behavioral norms, debt products, legal recovery frameworks, macroeconomic inflation/interest regimes, and credit bureau penetration differ substantially from the Egyptian retail banking market. Therefore, coefficients and score points estimated here **cannot** be deployed in Egypt without local bureau recalibration.
2. **Approval-Sample / Reject-Inference Bias:** The dataset contains only **approved and funded loans**. Rejected applicants (who typically have severe delinquencies, bankruptcies, or DTI > 35%) are absent, attenuating univariate risk slopes for payment-history variables such as `delinq_2yrs` and `pub_rec`.
3. **Mature-Cohort Filtering & Right-Censoring Considerations:** Restricting the analytical sample to 2012–2015 mature loans with terminal outcomes (`Fully Paid` vs. `Charged Off / Default`) eliminates right-censoring bias from active loans, but assumes historical 2012–2015 macroeconomic conditions (post-GFC US recovery) remain representative—whereas our cohort analysis already demonstrates a +2.37 pp upward drift from 2012–2013 to 2015.
4. **Self-Reported Income & Underwriting Adverse Selection:** `annual_inc` and `emp_length_years` are initially self-reported; furthermore, `verification_status` is endogenous to Lending Club's internal risk-based verification rules (explaining why `Verified` loans default at 13.06% vs. 12.01% for `Not Verified`).
5. **Structural Missingness & Historical Schema Cutoff:** Six enhanced bureau fields are jointly missing on 3,802 early-Train loans (`2012-08` to `2012-09`) due to a historical bureau-feed rollout, while `mths_since_last_delinq` (55.76%), `mths_since_recent_inq` (11.48%), `mo_sin_old_il_acct` (7.34%), and `emp_length_years` (4.83%) exhibit informative MNAR patterns requiring dedicated missing-value binning.
6. **Multicollinearity Within Pillars:** Pairs such as `credit_history_months`/`mo_sin_old_rev_tl_op` ($r = +0.93$) and `revol_util`/`bc_util` ($r = +0.83$) carry overlapping information; failing to prune or regularize them can cause sign reversals or inflated variance in logistic regression coefficients.

---

## 7. Team Integration Placeholders (Person 1 & Person 2)

> The sections below provide structured handoff tables to integrate Person 1's WOE/IV pipeline and Person 2's Logistic Regression & PDO Scorecard evaluation cleanly into the final unified project report.

### 7.1 WOE Binning & Information Value (IV) Summary — `[TO BE FILLED BY PERSON 1]`
- **Selected Features & IV Ranking Table:** `[TO BE FILLED BY PERSON 1 — insert top features by IV, bin counts, monotonicity verification, and WOE missing-bin treatment]`
- **Dropped Features (Low IV < 0.02 or High Collinearity):** `[TO BE FILLED BY PERSON 1 / PERSON 2 — list excluded variables and VIF checks]`

### 7.2 Logistic Regression Model Specification — `[TO BE FILLED BY PERSON 2]`
- **Final Model Formula, Coefficients ($\beta_j$), Standard Errors, p-values, and VIF:** `[TO BE FILLED BY PERSON 2 — insert final regularized/unregularized logistic regression summary table]`
- **Baseline / Benchmark Comparison (e.g., Logistic Regression vs. Tree Ensemble):** `[TO BE FILLED BY PERSON 2]`

### 7.3 PDO Credit Scorecard Calibration — `[TO BE FILLED BY PERSON 2]`
- **Scaling Parameters:** Target Score (`base_score`), Target Odds (`base_odds`), Points to Double the Odds (`PDO`), Factor, and Offset: `[TO BE FILLED BY PERSON 2]`
- **Scorecard Points Table & Score Distribution Bands (e.g., 300–850 i-Score-inspired scale):** `[TO BE FILLED BY PERSON 2]`

### 7.4 Out-of-Time Model Performance & Cohort Stability — `[TO BE FILLED BY PERSON 2]`

| Metric | Train (`2012-08`–`2013-12`) | Validation (`2014-01`–`2014-12`) | Test (`2015-01`–`2015-12`) |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` |
| **Gini Coefficient ($2\times\text{AUC}-1$)** | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` |
| **KS Statistic** | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` |
| **Brier Score / Log-Loss** | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` |
| **Mean Predicted PD vs. Actual DR** | `[TO BE FILLED BY PERSON 2]` vs. 12.49% | `[TO BE FILLED BY PERSON 2]` vs. 13.73% | `[TO BE FILLED BY PERSON 2]` vs. 14.86% |
| **Population Stability Index (PSI)** | Baseline (0.00) | `[TO BE FILLED BY PERSON 2]` | `[TO BE FILLED BY PERSON 2]` |

*Integration Hook:* Once Person 2 produces loan-level predictions (`pred_pd`, `credit_score`), regenerate the temporal monitoring charts directly via:
```python
from credit_scoring.cohort_analysis import build_cohort_table
from credit_scoring.plots import plot_cohort_trends

cohort_m = build_cohort_table(
    scored_df, date_col="issue_d", target_col="target", freq="M",
    pred_pd_col="pred_pd", score_col="credit_score",
    save_path="eda_outputs/tables/cohort_monthly_scored.csv",
)
plot_cohort_trends(cohort_m, freq_label="Monthly", save_path="eda_outputs/figures/cohort_monthly_scored.png")
```

---

## 8. Reproducibility Instructions

Run all commands from the `math` project root directory:

### 8.1 Environment Setup (`uv`)
```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python \
  pandas numpy pyarrow matplotlib seaborn jupyter ipykernel nbconvert pytest
```

### 8.2 Re-Execute the EDA Notebook & Regenerate All Tables, Figures, and HTML Report
```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 notebooks/01_data_audit_and_eda.ipynb

.venv/bin/jupyter nbconvert --to html --output-dir reports \
  notebooks/01_data_audit_and_eda.ipynb
```

### 8.3 Run Automated Verification Suite (`pytest`)
```bash
.venv/bin/pytest -v tests/test_person3_eda.py
```

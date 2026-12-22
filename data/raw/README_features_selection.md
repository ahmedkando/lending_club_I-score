# Lending Club Feature Dictionary and i-Score Category Mapping

This document explains the Lending Club variables selected for the credit-scoring project, how they map to the five publicly described i-Score categories, and why each variable may be useful when studying credit risk.

The mappings below are a **research framework inspired by the publicly described i-Score categories**. They do not reproduce the official Egyptian i-Score algorithm. The commonly reported category weights are included as background reference values; they are not coefficients that will be imposed on our Lending Club model.

## 1. Payment History

**i-Score category:** Payment history  
**Commonly reported reference weight:** 35%

Payment history concerns whether borrowers have previously failed to meet their financial obligations.

The selected variables are:

| Variable | Meaning | Why it is important |
|---|---|---|
| `delinq_2yrs` | Number of 30-or-more-day payment delinquencies during the previous two years | Measures recent repayment problems. |
| `mths_since_last_delinq` | Months since the borrower's latest recorded delinquency | Measures how recently a repayment problem occurred. |
| `pub_rec` | Number of derogatory public records | Indicates negative public credit records. |
| `pub_rec_bankruptcies` | Number of recorded public-record bankruptcies | Indicates serious previous financial difficulties. |
| `num_tl_90g_dpd_24m` | Number of accounts 90 or more days past due during the previous 24 months | Captures serious repayment delays. |

Previous delinquencies and serious negative credit events may help distinguish borrowers with different default risks.

### Example

Suppose we have two borrowers:

| Variable | Borrower A | Borrower B |
|---|---:|---:|
| `delinq_2yrs` | 0 | 4 |
| `mths_since_last_delinq` | Missing | 2 |
| `pub_rec` | 0 | 2 |

Borrower A has no reported recent delinquencies or derogatory public records. Borrower B has several recent delinquencies and public records. We would investigate whether Borrower B has a higher probability of default.

These variables are predictors, not proof that a particular borrower will default.

**Missing-value note:** A missing value for `mths_since_last_delinq` may indicate that no delinquency was recorded, but it may also reflect unavailable information. Do not automatically replace missing values with zero. A value of zero means the latest recorded delinquency occurred zero months ago.

## 2. Amounts Owed

**i-Score category:** Amounts owed / utilization  
**Commonly reported reference weight:** 30%

This category investigates how much debt a borrower has and how heavily they are using available credit.

| Variable | Meaning | Why it is important |
|---|---|---|
| `revol_bal` | Total outstanding revolving credit balance | Measures how much revolving debt the borrower currently carries. |
| `revol_util` | Percentage of available revolving credit being used | Measures revolving credit utilization. |
| `dti` | Debt-to-income ratio | Measures existing debt obligations relative to income. |
| `tot_cur_bal` | Total current balance across credit accounts | Measures overall outstanding account balances. |
| `total_bal_ex_mort` | Total balance excluding mortgage accounts | Measures non-mortgage debt. |
| `bc_util` | Utilization ratio across bankcard accounts | Measures how much bankcard credit is being used. |

These variables describe the borrower's financial obligations and utilization of credit.

### Difference between `revol_bal`, `revol_util`, and `bc_util`

**1. `revol_bal` — revolving balance**

This is the actual amount of revolving debt. For example, a borrower may owe $4,000 across revolving accounts.

**2. `revol_util` — revolving utilization**

This is the percentage of available revolving credit being used:

\[
\text{Revolving Utilization} = \frac{\text{Revolving Balance}}{\text{Revolving Credit Limit}} \times 100
\]

Suppose:

- Revolving balance = $4,000
- Revolving credit limit = $10,000

\[
\text{Revolving Utilization} = \frac{4000}{10000} \times 100 = 40\%
\]

**3. `bc_util` — bankcard utilization**

This measures utilization specifically across bankcard accounts. It is not necessarily identical to overall revolving utilization.

### Why DTI matters

DTI means **debt-to-income ratio**. Lending Club's historical DTI measure uses the borrower's monthly debt obligations, excluding mortgage and the requested Lending Club loan, divided by self-reported monthly income.

For example:

- Monthly debt payments included in the measure = $2,000
- Monthly income = $5,000

\[
DTI = \frac{2000}{5000} \times 100 = 40\%
\]

Under this definition, the borrower commits 40% of monthly income to the debt obligations included in the measure. This can be relevant when assessing repayment capacity.

## 3. Credit History

**i-Score category:** Length of credit history  
**Commonly reported reference weight:** 15%

This category investigates how long the borrower has maintained credit accounts.

| Variable | Meaning | Why it is important |
|---|---|---|
| `credit_history_months` | Months between the earliest recorded credit line and the loan issue date | Measures the overall length of recorded credit history. |
| `mo_sin_old_rev_tl_op` | Months since the oldest revolving account was opened | Measures the age of revolving credit history. |
| `mo_sin_old_il_acct` | Months since the oldest installment account was opened | Measures the age of installment credit history. |

### Example

| Borrower | Credit history |
|---|---:|
| A | 180 months |
| B | 12 months |

Borrower A has a longer recorded credit history. A longer history can provide more information about past financial behaviour. However, a long history does not automatically mean that someone is a good borrower; the behaviour recorded during that history also matters.

### Why create `credit_history_months` when `earliest_cr_line` already exists?

`earliest_cr_line` is a date, not a direct numerical measurement of credit-history length. We transform it into a numerical duration so that it can be analyzed more conveniently and considered during binning and modelling.

The project creates `credit_history_months` by calculating the difference, in calendar months, between `issue_d` and `earliest_cr_line`.

## 4. New Credit

**i-Score category:** New credit  
**Commonly reported reference weight:** 10%

This category focuses on recent credit applications and newly opened accounts.

| Variable | Meaning | Why it is important |
|---|---|---|
| `inq_last_6mths` | Number of credit inquiries during the previous six months, subject to the dataset's inquiry definition | Measures recent attempts to obtain credit. |
| `acc_open_past_24mths` | Number of accounts opened during the previous 24 months | Measures recent credit expansion. |
| `num_tl_op_past_12m` | Number of accounts opened during the previous 12 months | Measures very recent account opening. |
| `mths_since_recent_inq` | Months since the most recent inquiry | Measures how recently credit was requested. |

### Example

| Variable | Borrower A | Borrower B |
|---|---:|---:|
| `inq_last_6mths` | 0 | 7 |
| `acc_open_past_24mths` | 1 | 6 |
| `num_tl_op_past_12m` | 0 | 4 |

Borrower B has considerably more recent credit activity. This could indicate greater borrowing demand, although there can be legitimate reasons for additional inquiries and newly opened accounts. The statistical model will investigate how these variables relate to default risk.

## 5. Credit Mix

**i-Score category:** Types of credit used  
**Commonly reported reference weight:** 10%

Credit mix describes the different types of credit accounts maintained by the borrower.

| Variable | Meaning | Why it is important |
|---|---|---|
| `open_acc` | Number of currently open credit lines | Measures current account activity. |
| `total_acc` | Total number of credit lines in the credit file | Measures the breadth of recorded credit history. |
| `num_il_tl` | Number of installment accounts | Measures installment-credit usage. |
| `num_rev_accts` | Number of revolving accounts | Measures revolving-credit usage. |
| `mort_acc` | Number of mortgage accounts | Identifies mortgage-credit history. |

### Installment credit versus revolving credit

**Installment credit** involves borrowing a specified amount and repaying it through scheduled installments.

Examples:

- Personal loans
- Car loans
- Mortgages

**Revolving credit** allows a borrower to use credit up to a limit, repay some or all of the balance, and borrow again.

Examples:

- Credit cards
- Revolving credit lines

**Important:** These variables describe the number and types of accounts. They do not, by themselves, provide a complete measure of how responsibly the borrower uses each type.

## 6. Supplementary Features

These variables are not directly assigned to one of the five main i-Score categories in our feature dictionary. They are included as additional predictors that may help explain credit risk.

| Variable | Meaning | Why it is important |
|---|---|---|
| `annual_inc` | Borrower's self-reported annual income | Provides information about financial capacity. |
| `emp_length_years` | Employment length converted into years | Acts as a proxy for employment stability. |
| `home_ownership` | Housing status | Provides an additional socioeconomic and financial characteristic. |
| `verification_status` | Whether Lending Club verified the reported income | Provides information about the verification status of reported income. |

For example, two borrowers might have identical DTI values but different annual incomes. Their financial circumstances could still differ.

These supplementary features may provide additional predictive information, but they should be reported separately when interpreting the five main i-Score categories.

## Important Modelling Notes

1. **The reference weights are not model coefficients.** The commonly reported i-Score weights (35%, 30%, 15%, 10%, and 10%) are used as a conceptual reference. The Lending Club model will estimate its own statistical relationships from the data.
2. **The scorecard is not the official Egyptian i-Score.** Lending Club contains US loan-level data, and the official Egyptian bureau formula is not publicly disclosed. The project develops an independent, i-Score-inspired scorecard.
3. **Missing values need investigation.** A missing value does not always mean zero. Its meaning must be checked for each variable before imputation or binning.
4. **Variable availability can change over time.** Some Lending Club account-history variables may be unavailable in earlier loan vintages. Missingness should therefore be examined by `issue_d` before final feature selection.
5. **Avoid post-origination information.** Predictors used for the origination-time scorecard must be available at or before loan issuance. Repayment outcomes and other information recorded after issuance must not be used as predictors.
6. **Check overlapping information.** Variables such as `revol_util` and `bc_util`, or `pub_rec` and `pub_rec_bankruptcies`, may contain related information. Investigate correlations and redundancy during feature selection.

## Dataset

The project uses the [Lending Club Loan Data CSV dataset on Kaggle](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv). Always verify variable definitions and availability against the exact dataset snapshot used by the project.

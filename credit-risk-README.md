# Who Will Repay? Credit Risk Scoring and a Profit-Based Approval Rule

**Business question:** A consumer lender wants to approve as many good customers as
possible while keeping losses from defaults low. Which applicants are risky, why, and
**where should the approval cut-off be to maximise profit?**

**Data:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data):
about 307k real loan applications (with whether each one defaulted) plus 1.7M records
from the credit bureau about applicants' past loans.

**Tools:** SQL (SQLite: joins, aggregation, NTILE, CASE logic), Python (pandas,
scikit-learn), matplotlib, Power BI / Tableau for the dashboard.

---

## Key findings

Data: 307,511 loan applications with an **8.07%** default rate; 14.3% of applicants have
no credit bureau record. Results are on a 20% held-out test set.

- **The model ranks risk well.** Gradient boosting reached **AUC 0.768 (Gini 0.536,
  KS 0.401)**, beating logistic regression (AUC 0.752). Gini values around 0.5 are
  typical of production consumer-lending scorecards.
- **Risk is very uneven.** The riskiest 10% of applicants (grade E) default **28.2%** of
  the time, about **15x** the safest 30% (grade A, **1.9%**).
- **What drives risk:** the three external credit scores, loan length (longer loans are
  riskier) and years in the current job. Without the external scores, AUC drops to
  **0.735**, so the lender's own data still carries real signal. That matters for the
  14% of applicants with no bureau history.
- **A profit-based cut-off beats approving everyone.** Approving the lowest-risk
  **83.4%** of applicants raises expected profit by **about 20%** (+351M on the test
  set) and cuts the default rate among approved loans from **8.07% to 4.99%**.
- **The probabilities can be trusted.** The simple break-even rule (approve if the
  predicted default probability is at most 14.3%), set without any tuning, lands within
  **0.3%** of the best cut-off's profit.
- **Fairness needs watching.** Gender is not a model input, yet women are approved more
  often than men (**86.1% vs 78.2%**), mirroring a real difference in default rates
  (4.56% vs 5.90% among approved). Approval also rises steeply with age, from
  **64.8%** for under-25s to **93.7%** for 55+.

**Recommendation:**
- **Grades A-B:** auto-approve.
- **Grades C-D:** manual review or a smaller loan.
- **Grade E:** decline.
- Set the cut-off near the break-even point and re-check it whenever margins or loss
  rates change.
- Before using the model for real decisions, test a version **without age** and monitor
  approval rates by gender and age, because those gaps may not be acceptable under
  local lending rules.

*Profit figures assume 10% profit on a repaid loan and 60% loss on a default; amounts are
in the dataset's currency units.*

## Charts

![Default rate by risk grade](images/05_risk_grades.png)

![Profit vs approval rate](images/06_profit_vs_approval_rate.png)

![What drives the score](images/04_feature_importance.png)

---

## Approach

1. **Features in SQL (`sql/01_build_features.sql`).** Summarises each applicant's credit
   bureau history (past loans, overdue loans, bad debts, active debt) and joins it to the
   application. Adds ratios lenders use: loan-to-income, payment-to-income, debt-to-income.
2. **Analysis (`sql/analysis/`).** Default rate by age, job length, income type, education,
   affordability, external score, bureau history and occupation.
3. **Models (`src/run_analysis.py`).** Three models on an 80/20 train/test split:
   - Logistic regression (simple and explainable, like a traditional scorecard)
   - Gradient boosting (more flexible)
   - Gradient boosting **without** the external scores, to show how much the
     lender's own data adds
   Measured with AUC, Gini and KS (the standard credit-risk metrics), and a
   calibration check that predicted probabilities match actual default rates.
4. **Explainability.** Permutation importance: how much the model gets worse when each
   feature is shuffled.
5. **Business layer.**
   - **Risk grades A-E** with the actual default rate in each.
   - **Profit curve:** approve applicants from safest to riskiest and find the cut-off
     where expected profit peaks. The margin and loss rate are assumptions set at the
     top of `run_analysis.py` (10% profit on a repaid loan, 60% loss on a default).
   - **Fairness check:** approval rates by gender and age group.

### Data decisions worth knowing (interviewers ask about these)

| Decision | Why |
|---|---|
| `DAYS_EMPLOYED = 365243` becomes "not employed" plus a flag | It's a placeholder (about 1,000 years) for pensioners and the unemployed; left in, it ruins averages and models |
| Gender is not a model input | Using it in credit decisions is unfair and illegal in many countries; it is kept only to check outcomes |
| Pick the best model by AUC, then check calibration | Ranking customers and getting probabilities right are different jobs; pricing and profit need the second |
| Judge the cut-off by profit, not accuracy | 92% of loans are repaid, so "approve everyone" is 92% accurate and still loses money |
| Also report the break-even rule (default probability <= margin / (margin + loss)) | The profit-maximising cut-off is chosen on the test set, which flatters it a little; the break-even rule needs no tuning |

### Limitations

- Profit depends on the margin and loss assumptions; a real lender would use its own.
- Only applications that were *approved* have repayment outcomes, so the model never
  sees people who were rejected (a known issue called reject inference).
- Age is a model input; check local lending rules before using it in real decisions.
- No time-based validation: the data has no application dates.

---

## How to run it

```bash
pip install -r requirements.txt

# 1. On Kaggle, open the competition page, accept the rules, then download
#    application_train.csv and bureau.csv into data/raw/
# 2. Load them into a local database (about 1-2 minutes)
python src/load_data.py
# 3. Run everything: tables, models, charts and outputs/findings.md (a few minutes)
python src/run_analysis.py
```

**Try it without downloading anything** (synthetic data, for testing only; its numbers mean nothing):

```bash
python tests/make_sample_data.py
python src/load_data.py --raw tests/sample_data --db data/sample.db
python src/run_analysis.py --db data/sample.db --out outputs_sample
```

## Dashboard plan (Power BI or Tableau)

Load the CSVs from `outputs/tables/`. One page, top to bottom:

1. **KPI row** (`a01_overview`): applications, default rate, average loan, % with no bureau record.
2. **Who defaults** (`a02`-`a08`): default rate by age, job length, bureau history and affordability.
3. **Model quality** (`model_metrics`): AUC / Gini / KS for the three models.
4. **Risk grades** (`risk_grades`): share of applicants and default rate per grade.
5. **Decision** (`scored_test_set`): a what-if slider for the cut-off showing approvals,
   default rate and profit.
6. **Fairness** (`fairness_check`): approval rate by gender and age group.

## Project structure

```
data/raw/                 application_train.csv, bureau.csv (not committed)
sql/01_build_features.sql
sql/analysis/             a01 ... a09, one question each
src/load_data.py          CSV -> SQLite
src/run_analysis.py       features + queries + models + grades + profit + charts + findings
tests/make_sample_data.py synthetic test data
outputs/                  tables, charts, findings.md, credit_model.joblib
```

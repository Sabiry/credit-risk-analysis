-- Affordability: share of income going to the loan payment, in 10 equal groups
WITH b AS (
    SELECT is_default, annuity_to_income,
           NTILE(10) OVER (ORDER BY annuity_to_income) AS decile
    FROM loan_features WHERE annuity_to_income IS NOT NULL
)
SELECT decile,
       ROUND(MIN(annuity_to_income) * 100, 1) AS min_pct_income_to_payment,
       ROUND(MAX(annuity_to_income) * 100, 1) AS max_pct_income_to_payment,
       COUNT(*)                                AS applications,
       ROUND(100.0 * AVG(is_default), 2)       AS pct_default
FROM b GROUP BY decile ORDER BY decile;

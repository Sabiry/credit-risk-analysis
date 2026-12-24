-- Headline numbers
SELECT COUNT(*)                                     AS applications,
       SUM(is_default)                              AS defaults,
       ROUND(100.0 * AVG(is_default), 2)            AS pct_default,
       ROUND(AVG(credit_amount), 0)                 AS avg_credit,
       ROUND(AVG(income), 0)                        AS avg_income,
       ROUND(AVG(credit_to_income), 2)              AS avg_credit_to_income,
       ROUND(100.0 * AVG(no_bureau_record), 1)      AS pct_no_bureau_record,
       ROUND(100.0 * AVG(not_employed_flag), 1)     AS pct_not_employed,
       ROUND(SUM(CASE WHEN is_default = 1 THEN credit_amount ELSE 0 END), 0) AS credit_in_default
FROM loan_features;

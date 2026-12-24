-- Fairness context only: gender is NOT used by the model
SELECT gender, COUNT(*) AS applications, ROUND(100.0 * AVG(is_default), 2) AS pct_default
FROM loan_features WHERE gender IN ('M', 'F') GROUP BY gender;

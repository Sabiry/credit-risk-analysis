-- Default rate by income type and education
SELECT 'income_type' AS dimension, income_type AS value,
       COUNT(*) AS applications, ROUND(100.0 * AVG(is_default), 2) AS pct_default
FROM loan_features GROUP BY income_type HAVING COUNT(*) >= 100
UNION ALL
SELECT 'education', education,
       COUNT(*), ROUND(100.0 * AVG(is_default), 2)
FROM loan_features GROUP BY education HAVING COUNT(*) >= 100
ORDER BY dimension, pct_default DESC;

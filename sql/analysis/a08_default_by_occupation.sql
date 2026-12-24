-- Default rate by occupation
SELECT occupation,
       COUNT(*)                            AS applications,
       ROUND(100.0 * AVG(is_default), 2)   AS pct_default,
       ROUND(AVG(income), 0)               AS avg_income
FROM loan_features
GROUP BY occupation HAVING COUNT(*) >= 100
ORDER BY pct_default DESC;

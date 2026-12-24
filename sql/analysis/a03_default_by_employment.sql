-- Default rate by years in current job (pensioners/unemployed shown separately)
SELECT CASE WHEN not_employed_flag = 1 THEN '0. Pensioner / not employed'
            WHEN years_employed < 1  THEN '1. Under 1 year'
            WHEN years_employed < 3  THEN '2. 1-3 years'
            WHEN years_employed < 5  THEN '3. 3-5 years'
            WHEN years_employed < 10 THEN '4. 5-10 years'
            ELSE '5. 10+ years' END          AS employment_band,
       COUNT(*)                              AS applications,
       ROUND(100.0 * AVG(is_default), 2)     AS pct_default
FROM loan_features GROUP BY 1 ORDER BY 1;

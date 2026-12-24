-- Default rate by age band
SELECT CASE WHEN age_years < 25 THEN '1. Under 25'
            WHEN age_years < 35 THEN '2. 25-34'
            WHEN age_years < 45 THEN '3. 35-44'
            WHEN age_years < 55 THEN '4. 45-54'
            ELSE '5. 55+' END                AS age_band,
       COUNT(*)                              AS applications,
       ROUND(100.0 * AVG(is_default), 2)     AS pct_default
FROM loan_features GROUP BY 1 ORDER BY 1;

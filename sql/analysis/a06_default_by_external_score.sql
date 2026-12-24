-- External credit scores: average of whichever of the 3 scores exist, in 10 groups
WITH s AS (
    SELECT is_default,
           (COALESCE(ext_score_1, 0) + COALESCE(ext_score_2, 0) + COALESCE(ext_score_3, 0))
           / NULLIF((ext_score_1 IS NOT NULL) + (ext_score_2 IS NOT NULL) + (ext_score_3 IS NOT NULL), 0)
           AS ext_score_avg
    FROM loan_features
),
b AS (
    SELECT *, NTILE(10) OVER (ORDER BY ext_score_avg) AS decile
    FROM s WHERE ext_score_avg IS NOT NULL
)
SELECT decile,
       ROUND(MIN(ext_score_avg), 3)        AS min_score,
       ROUND(MAX(ext_score_avg), 3)        AS max_score,
       COUNT(*)                            AS applications,
       ROUND(100.0 * AVG(is_default), 2)   AS pct_default
FROM b GROUP BY decile ORDER BY decile;

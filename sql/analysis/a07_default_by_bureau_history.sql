-- Past credit behaviour from the credit bureau
SELECT CASE WHEN no_bureau_record = 1             THEN '0. No bureau record'
            WHEN bureau_bad_debts > 0
              OR bureau_loans_overdue_now > 0     THEN '3. Bad debt or overdue now'
            WHEN bureau_loans_ever_overdue > 0    THEN '2. Was overdue before'
            ELSE                                       '1. Clean history' END AS bureau_history,
       COUNT(*)                                AS applications,
       ROUND(100.0 * AVG(is_default), 2)       AS pct_default,
       ROUND(AVG(bureau_loans), 1)             AS avg_past_loans
FROM loan_features GROUP BY 1 ORDER BY 1;

-- =====================================================================
-- 01_build_features.sql
-- Builds one clean row per loan application, with credit-bureau history.
--
-- Definitions:
--   default (TARGET = 1) = client had payment difficulties: late more than
--                          X days on at least one of the first Y installments
--                          (as defined by Home Credit)
--   DAYS_* columns are negative days before the application date, so they
--   are converted to positive years here.
--   DAYS_EMPLOYED = 365243 is a placeholder (about 1,000 years) used for
--   pensioners and unemployed people. It is turned into NULL plus a flag,
--   otherwise it would wreck any average or model.
-- =====================================================================

DROP TABLE IF EXISTS bureau_summary;
CREATE TABLE bureau_summary AS
SELECT SK_ID_CURR,
       COUNT(*)                                                       AS bureau_loans,
       SUM(CASE WHEN CREDIT_ACTIVE = 'Active'   THEN 1 ELSE 0 END)    AS bureau_active_loans,
       SUM(CASE WHEN CREDIT_ACTIVE = 'Bad debt' THEN 1 ELSE 0 END)    AS bureau_bad_debts,
       SUM(CASE WHEN CREDIT_DAY_OVERDUE > 0     THEN 1 ELSE 0 END)    AS bureau_loans_overdue_now,
       SUM(CASE WHEN AMT_CREDIT_MAX_OVERDUE > 0 THEN 1 ELSE 0 END)    AS bureau_loans_ever_overdue,
       MAX(COALESCE(AMT_CREDIT_MAX_OVERDUE, 0))                       AS bureau_max_overdue_amt,
       SUM(COALESCE(CNT_CREDIT_PROLONG, 0))                           AS bureau_prolongations,
       SUM(CASE WHEN CREDIT_ACTIVE = 'Active'
                THEN COALESCE(AMT_CREDIT_SUM_DEBT, 0) ELSE 0 END)     AS bureau_active_debt,
       SUM(CASE WHEN CREDIT_ACTIVE = 'Active'
                THEN COALESCE(AMT_CREDIT_SUM, 0) ELSE 0 END)          AS bureau_active_credit,
       ROUND(-MAX(DAYS_CREDIT) / 365.25, 2)                           AS years_since_last_bureau_loan,
       ROUND(-MIN(DAYS_CREDIT) / 365.25, 2)                           AS years_of_credit_history,
       SUM(CASE WHEN CREDIT_TYPE IN ('Microloan', 'Loan for business development')
                THEN 1 ELSE 0 END)                                    AS bureau_microloans
FROM bureau
GROUP BY SK_ID_CURR;

CREATE INDEX ix_bs_id ON bureau_summary(SK_ID_CURR);


DROP TABLE IF EXISTS loan_features;
CREATE TABLE loan_features AS
SELECT a.SK_ID_CURR                                         AS loan_id,
       a.TARGET                                             AS is_default,
       -- loan
       a.NAME_CONTRACT_TYPE                                 AS contract_type,
       a.AMT_CREDIT                                         AS credit_amount,
       a.AMT_ANNUITY                                        AS annuity,
       a.AMT_GOODS_PRICE                                    AS goods_price,
       ROUND(a.AMT_CREDIT / NULLIF(a.AMT_INCOME_TOTAL, 0), 3)  AS credit_to_income,
       ROUND(a.AMT_ANNUITY / NULLIF(a.AMT_INCOME_TOTAL, 0), 4) AS annuity_to_income,
       ROUND(a.AMT_CREDIT / NULLIF(a.AMT_ANNUITY, 0), 2)       AS loan_term_years_approx,
       ROUND(a.AMT_CREDIT / NULLIF(a.AMT_GOODS_PRICE, 0), 3)   AS credit_to_goods,
       -- person
       a.CODE_GENDER                                        AS gender,   -- fairness check only, NOT a model input
       ROUND(-a.DAYS_BIRTH / 365.25, 1)                     AS age_years,
       a.CNT_CHILDREN                                       AS children,
       a.CNT_FAM_MEMBERS                                    AS family_members,
       a.NAME_FAMILY_STATUS                                 AS family_status,
       a.NAME_EDUCATION_TYPE                                AS education,
       a.NAME_HOUSING_TYPE                                  AS housing,
       a.FLAG_OWN_CAR                                       AS owns_car,
       a.FLAG_OWN_REALTY                                    AS owns_home,
       a.OWN_CAR_AGE                                        AS car_age,
       -- work and income
       a.AMT_INCOME_TOTAL                                   AS income,
       a.NAME_INCOME_TYPE                                   AS income_type,
       COALESCE(a.OCCUPATION_TYPE, 'Unknown')               AS occupation,
       a.ORGANIZATION_TYPE                                  AS organization,
       CASE WHEN a.DAYS_EMPLOYED = 365243 THEN NULL
            ELSE ROUND(-a.DAYS_EMPLOYED / 365.25, 1) END    AS years_employed,
       CASE WHEN a.DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END AS not_employed_flag,
       -- stability signals
       ROUND(-a.DAYS_REGISTRATION / 365.25, 1)              AS years_since_registration,
       ROUND(-a.DAYS_ID_PUBLISH / 365.25, 1)                AS years_since_id_change,
       ROUND(-a.DAYS_LAST_PHONE_CHANGE / 365.25, 2)         AS years_since_phone_change,
       a.REGION_RATING_CLIENT_W_CITY                        AS region_rating,
       a.REGION_POPULATION_RELATIVE                         AS region_population,
       -- external scores and social circle
       a.EXT_SOURCE_1                                       AS ext_score_1,
       a.EXT_SOURCE_2                                       AS ext_score_2,
       a.EXT_SOURCE_3                                       AS ext_score_3,
       a.DEF_30_CNT_SOCIAL_CIRCLE                           AS social_circle_defaults_30d,
       a.DEF_60_CNT_SOCIAL_CIRCLE                           AS social_circle_defaults_60d,
       a.AMT_REQ_CREDIT_BUREAU_YEAR                         AS bureau_enquiries_last_year,
       -- credit bureau history (0 loans when the person has no bureau record)
       COALESCE(b.bureau_loans, 0)                          AS bureau_loans,
       COALESCE(b.bureau_active_loans, 0)                   AS bureau_active_loans,
       COALESCE(b.bureau_bad_debts, 0)                      AS bureau_bad_debts,
       COALESCE(b.bureau_loans_overdue_now, 0)              AS bureau_loans_overdue_now,
       COALESCE(b.bureau_loans_ever_overdue, 0)             AS bureau_loans_ever_overdue,
       COALESCE(b.bureau_max_overdue_amt, 0)                AS bureau_max_overdue_amt,
       COALESCE(b.bureau_prolongations, 0)                  AS bureau_prolongations,
       COALESCE(b.bureau_active_debt, 0)                    AS bureau_active_debt,
       ROUND(COALESCE(b.bureau_active_debt, 0) / NULLIF(a.AMT_INCOME_TOTAL, 0), 3) AS bureau_debt_to_income,
       b.years_since_last_bureau_loan,
       b.years_of_credit_history,
       COALESCE(b.bureau_microloans, 0)                     AS bureau_microloans,
       CASE WHEN b.SK_ID_CURR IS NULL THEN 1 ELSE 0 END     AS no_bureau_record
FROM applications a
LEFT JOIN bureau_summary b ON b.SK_ID_CURR = a.SK_ID_CURR;

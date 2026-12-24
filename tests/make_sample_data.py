"""
Makes a SYNTHETIC dataset with the same file names and columns this project
uses from the Home Credit data, so the pipeline can be tested without
downloading anything. The numbers are made up: never report results from it.

Usage:
    python tests/make_sample_data.py        # writes tests/sample_data/
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "sample_data"
rng = np.random.default_rng(11)
N = 20_000


def pick(options, p, n=N):
    return rng.choice(options, n, p=p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = np.arange(100002, 100002 + N)
    age = rng.uniform(21, 69, N)
    income_type = pick(["Working", "Commercial associate", "Pensioner", "State servant",
                        "Unemployed"], [.52, .23, .18, .069, .001])
    pension = np.isin(income_type, ["Pensioner", "Unemployed"])
    years_emp = np.minimum(rng.exponential(6, N), age - 18)
    days_emp = np.where(pension, 365243, -(years_emp * 365.25).astype(int))
    income = np.round(rng.lognormal(11.9, 0.5, N), -2)
    credit = np.round(rng.lognormal(13.1, 0.6, N), -3)
    annuity = np.round(credit / rng.uniform(10, 30, N), 1)
    ext2 = np.clip(rng.beta(4, 2, N), 0, 1)
    ext3 = np.where(rng.random(N) < .2, np.nan, np.clip(ext2 * .5 + rng.beta(3, 2, N) * .5, 0, 1))
    ext1 = np.where(rng.random(N) < .55, np.nan, np.clip(age / 70 * .6 + rng.beta(2, 2, N) * .4, 0, 1))
    education = pick(["Secondary / secondary special", "Higher education", "Incomplete higher",
                      "Lower secondary"], [.71, .24, .035, .015])

    # bureau records (some applicants have none)
    has_bureau = rng.random(N) < .86
    n_loans = np.where(has_bureau, rng.poisson(5, N) + 1, 0)
    owner = np.repeat(ids, n_loans)
    m = len(owner)
    overdue_hist = rng.random(m) < .07
    bureau = pd.DataFrame({
        "SK_ID_CURR": owner, "SK_ID_BUREAU": np.arange(5000000, 5000000 + m),
        "CREDIT_ACTIVE": rng.choice(["Closed", "Active", "Sold", "Bad debt"], m, p=[.62, .37, .008, .002]),
        "DAYS_CREDIT": -rng.integers(1, 2900, m),
        "CREDIT_DAY_OVERDUE": np.where(rng.random(m) < .01, rng.integers(1, 200, m), 0),
        "AMT_CREDIT_MAX_OVERDUE": np.where(overdue_hist, np.round(rng.lognormal(8, 1.5, m)), 0),
        "CNT_CREDIT_PROLONG": np.where(rng.random(m) < .005, 1, 0),
        "AMT_CREDIT_SUM": np.round(rng.lognormal(12, 1.2, m)),
        "AMT_CREDIT_SUM_DEBT": np.round(rng.lognormal(10.5, 1.5, m)),
        "AMT_CREDIT_SUM_OVERDUE": 0.0,
        "CREDIT_TYPE": rng.choice(["Consumer credit", "Credit card", "Car loan", "Mortgage",
                                   "Microloan"], m, p=[.73, .23, .016, .011, .013]),
    })
    bad = (bureau.assign(b=(bureau.CREDIT_ACTIVE == "Bad debt") | (bureau.CREDIT_DAY_OVERDUE > 0)
                         | (bureau.AMT_CREDIT_MAX_OVERDUE > 0))
           .groupby("SK_ID_CURR").b.max().reindex(ids, fill_value=False).to_numpy())

    # default probability: driven by external scores, age, job, affordability, history
    logit = (-2.2 - 3.0 * (np.nan_to_num(ext3, nan=.5) - .5) - 2.5 * (ext2 - .6)
             - 0.02 * (age - 40) + 0.4 * (np.where(pension, 5, years_emp) < 1)
             + 2.5 * (annuity / income - .18) + 0.5 * bad + 0.2 * (~has_bureau)
             + 0.3 * (education == "Lower secondary") - 0.3 * (education == "Higher education"))
    target = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)

    occupations = ["Laborers", "Sales staff", "Core staff", "Managers", "Drivers",
                   "High skill tech staff", "Accountants", "Medicine staff", "Security staff",
                   "Cooking staff"]
    orgs = ["Business Entity Type 3", "XNA", "Self-employed", "Other", "Medicine", "Government",
            "School", "Trade: type 7", "Construction", "Transport: type 4"]
    app = pd.DataFrame({
        "SK_ID_CURR": ids, "TARGET": target,
        "NAME_CONTRACT_TYPE": pick(["Cash loans", "Revolving loans"], [.9, .1]),
        "CODE_GENDER": pick(["F", "M"], [.66, .34]),
        "FLAG_OWN_CAR": pick(["N", "Y"], [.66, .34]),
        "FLAG_OWN_REALTY": pick(["Y", "N"], [.69, .31]),
        "CNT_CHILDREN": rng.poisson(.4, N),
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": np.round(credit * rng.uniform(.8, 1.0, N), -3),
        "NAME_INCOME_TYPE": income_type, "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": pick(["Married", "Single / not married", "Civil marriage",
                                    "Separated", "Widow"], [.64, .15, .1, .06, .05]),
        "NAME_HOUSING_TYPE": pick(["House / apartment", "With parents", "Municipal apartment",
                                   "Rented apartment"], [.89, .05, .04, .02]),
        "REGION_POPULATION_RELATIVE": np.round(rng.uniform(.001, .07, N), 6),
        "DAYS_BIRTH": -(age * 365.25).astype(int), "DAYS_EMPLOYED": days_emp,
        "DAYS_REGISTRATION": -rng.integers(0, 20000, N),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, N),
        "OWN_CAR_AGE": np.nan,
        "OCCUPATION_TYPE": np.where(pension, None, rng.choice(occupations, N)),
        "CNT_FAM_MEMBERS": rng.integers(1, 5, N),
        "REGION_RATING_CLIENT_W_CITY": pick([1, 2, 3], [.11, .75, .14]),
        "ORGANIZATION_TYPE": np.where(pension, "XNA", rng.choice(orgs, N)),
        "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
        "DEF_30_CNT_SOCIAL_CIRCLE": rng.poisson(.15, N),
        "DEF_60_CNT_SOCIAL_CIRCLE": rng.poisson(.1, N),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 4000, N),
        "AMT_REQ_CREDIT_BUREAU_YEAR": np.where(rng.random(N) < .13, np.nan, rng.poisson(1.9, N)),
    })
    own_car = app.FLAG_OWN_CAR == "Y"
    app.loc[own_car, "OWN_CAR_AGE"] = rng.integers(0, 25, own_car.sum())

    app.to_csv(OUT / "application_train.csv", index=False)
    bureau.to_csv(OUT / "bureau.csv", index=False)
    print(f"Synthetic sample written to {OUT}: {N:,} applications "
          f"({target.mean():.1%} default), {m:,} bureau records")


if __name__ == "__main__":
    main()

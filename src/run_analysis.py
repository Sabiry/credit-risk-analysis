"""
Step 2: Build features, run the SQL analyses, train and compare credit risk
models, turn scores into risk grades and an approval rule that maximises
expected profit, check fairness, draw charts and write a findings summary.

Usage:
    python src/run_analysis.py                        # uses data/credit.db
    python src/run_analysis.py --db data/sample.db --out outputs_sample
"""
import argparse
import sqlite3
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
SEED = 42

# ---- Business assumptions (change these to match a real lender) ----------
PROFIT_MARGIN = 0.10        # profit on a repaid loan, as a share of the credit amount
LOSS_GIVEN_DEFAULT = 0.60   # share of the credit amount lost when a loan defaults

# ---- Model inputs ---------------------------------------------------------
CATEGORICAL = ["contract_type", "family_status", "education", "housing", "owns_car",
               "owns_home", "income_type", "occupation", "organization"]
NUMERIC = ["credit_amount", "annuity", "goods_price", "credit_to_income", "annuity_to_income",
           "loan_term_years_approx", "credit_to_goods", "age_years", "children",
           "family_members", "car_age", "income", "years_employed", "not_employed_flag",
           "years_since_registration", "years_since_id_change", "years_since_phone_change",
           "region_rating", "region_population", "ext_score_1", "ext_score_2", "ext_score_3",
           "social_circle_defaults_30d", "social_circle_defaults_60d",
           "bureau_enquiries_last_year", "bureau_loans", "bureau_active_loans",
           "bureau_bad_debts", "bureau_loans_overdue_now", "bureau_loans_ever_overdue",
           "bureau_max_overdue_amt", "bureau_prolongations", "bureau_active_debt",
           "bureau_debt_to_income", "years_since_last_bureau_loan", "years_of_credit_history",
           "bureau_microloans", "no_bureau_record"]
EXT = ["ext_score_1", "ext_score_2", "ext_score_3"]
# gender is deliberately left out of the model; it is used only to check fairness

# ---- Chart style ------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.dpi": 120, "savefig.bbox": "tight",
})


# ============================================================================
# SQL
# ============================================================================
def build_and_query(db: Path, out_tables: Path):
    out_tables.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as con:
        con.executescript((SQL_DIR / "01_build_features.sql").read_text())
        res = {}
        for f in sorted((SQL_DIR / "analysis").glob("*.sql")):
            df = pd.read_sql_query(f.read_text(), con)
            df.to_csv(out_tables / f"{f.stem}.csv", index=False)
            res[f.stem] = df
            print(f"  {f.stem:<40} {len(df):>4} rows")
        data = pd.read_sql_query("SELECT * FROM loan_features", con)
    return res, data


# ============================================================================
# Models
# ============================================================================
def logistic_model(num, cat):
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=50))]), cat),
    ])
    return Pipeline([("prep", prep),
                     ("model", LogisticRegression(max_iter=2000, C=0.5))])


def boosting_model(num, cat):
    # categories become integer codes; unknown/missing -> -1, which the model treats as missing
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), cat),
        ("num", "passthrough", num),
    ])
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, categorical_features=list(range(len(cat))),
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
        random_state=SEED)
    return Pipeline([("prep", prep), ("model", model)])


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate(name, y, p):
    auc = roc_auc_score(y, p)
    return {"model": name, "roc_auc": auc, "gini": 2 * auc - 1,
            "pr_auc": average_precision_score(y, p), "ks": ks_stat(y, p),
            "brier": brier_score_loss(y, p)}


def train_models(data):
    for c in CATEGORICAL:
        data[c] = data[c].astype("object")
    X, y = data[NUMERIC + CATEGORICAL], data["is_default"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    num_no_ext = [c for c in NUMERIC if c not in EXT]
    specs = {
        "Logistic regression": logistic_model(NUMERIC, CATEGORICAL),
        "Gradient boosting": boosting_model(NUMERIC, CATEGORICAL),
        "Gradient boosting (no external scores)": boosting_model(num_no_ext, CATEGORICAL),
    }
    fitted, preds, metrics = {}, {}, []
    for name, pipe in specs.items():
        t = time.time()
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        fitted[name], preds[name] = pipe, p
        metrics.append(evaluate(name, y_te, p))
        print(f"  {name:<40} AUC {metrics[-1]['roc_auc']:.3f}  ({time.time() - t:.0f}s)")
    return fitted, preds, pd.DataFrame(metrics), X_te, y_te


def importance(pipe, X_te, y_te, n=10_000):
    idx = np.random.default_rng(SEED).choice(len(X_te), min(n, len(X_te)), replace=False)
    Xs, ys = X_te.iloc[idx], y_te.iloc[idx]
    r = permutation_importance(pipe, Xs, ys, scoring="roc_auc", n_repeats=3,
                               random_state=SEED, n_jobs=1)
    return (pd.DataFrame({"feature": Xs.columns, "auc_drop": r.importances_mean})
            .sort_values("auc_drop", ascending=False))


# ============================================================================
# Business layer: grades, approval rule, fairness
# ============================================================================
GRADES = [("A", 0.30), ("B", 0.25), ("C", 0.20), ("D", 0.15), ("E", 0.10)]


def risk_grades(pd_scores, y, credit):
    df = pd.DataFrame({"pd": pd_scores, "y": y.to_numpy(), "credit": credit.to_numpy()})
    df = df.sort_values("pd").reset_index(drop=True)
    edges = np.cumsum([0] + [s for _, s in GRADES]) * len(df)
    df["grade"] = pd.cut(df.index, bins=edges, labels=[g for g, _ in GRADES],
                         right=False, include_lowest=True)
    out = df.groupby("grade", observed=True).agg(
        applications=("y", "size"), defaults=("y", "sum"),
        pct_default=("y", "mean"), avg_predicted_pd=("pd", "mean"),
        min_pd=("pd", "min"), max_pd=("pd", "max")).reset_index()
    out["pct_default"] *= 100
    out["avg_predicted_pd"] *= 100
    out["pct_of_applications"] = 100 * out.applications / out.applications.sum()
    return out


def profit_curve(pd_scores, y, credit):
    """Approve the lowest-risk applicants first; track profit as more are approved."""
    order = np.argsort(pd_scores)
    yv, cv = y.to_numpy()[order], credit.to_numpy()[order]
    gain = np.where(yv == 1, -LOSS_GIVEN_DEFAULT * cv, PROFIT_MARGIN * cv)
    cum = np.cumsum(gain)
    n = len(yv)
    curve = pd.DataFrame({
        "approval_rate": np.arange(1, n + 1) / n * 100,
        "profit": cum,
        "default_rate_approved": np.cumsum(yv) / np.arange(1, n + 1) * 100,
        "pd_cutoff": np.asarray(pd_scores)[order],
    })
    best = curve.iloc[int(np.argmax(cum))]
    return curve, best


def fairness(pd_scores, cutoff, test_rows):
    df = test_rows.copy()
    df["approved"] = (pd_scores <= cutoff).astype(int)
    df["age_band"] = pd.cut(df.age_years, [0, 25, 35, 45, 55, 200],
                            labels=["Under 25", "25-34", "35-44", "45-54", "55+"], right=False)
    rows = []
    for col in ["gender", "age_band"]:
        g = df[df[col].isin(["M", "F"])] if col == "gender" else df
        for val, s in g.groupby(col, observed=True):
            appr = s[s.approved == 1]
            rows.append({"group": col, "value": str(val), "applications": len(s),
                         "approval_rate": 100 * s.approved.mean(),
                         "default_rate_if_approved": 100 * appr.is_default.mean() if len(appr) else np.nan,
                         "actual_default_rate": 100 * s.is_default.mean()})
    return pd.DataFrame(rows)


# ============================================================================
# Charts
# ============================================================================
def _labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9, color=INK, xytext=(0, 3),
                    textcoords="offset points")


def _short(s):
    return str(s).split(". ", 1)[-1]


def make_charts(res, metrics, preds, y_te, imp, grades, curve, best, approve_all, out):
    out.mkdir(parents=True, exist_ok=True)

    # 1. Default rate by external score decile
    d = res["a06_default_by_external_score"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(d.decile.astype(str), d.pct_default, color=BLUE, width=0.65)
    _labels(ax, bars, lambda v: f"{v:.1f}%")
    ax.set_title("Default rate by external credit score (1 = lowest score)")
    ax.set_xlabel("Score group (10 equal-size groups)"); ax.set_ylabel("% defaulted")
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "01_default_by_external_score.png"); plt.close(fig)

    # 2. Default rate by bureau history and by employment
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, col, title in [
        (axes[0], "a07_default_by_bureau_history", "bureau_history", "By credit bureau history"),
        (axes[1], "a03_default_by_employment", "employment_band", "By years in current job")]:
        d = res[key]
        bars = ax.bar([_short(v) for v in d[col]], d.pct_default, color=BLUE, width=0.65)
        _labels(ax, bars, lambda v: f"{v:.1f}%")
        ax.set_title(title); ax.set_ylabel("% defaulted")
        ax.tick_params(axis="x", rotation=25); ax.grid(axis="x", visible=False)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    fig.savefig(out / "02_default_by_history_and_job.png"); plt.close(fig)

    # 3. ROC curves
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for (name, p), color in zip(preds.items(), [INK_2, BLUE, ORANGE]):
        fpr, tpr, _ = roc_curve(y_te, p)
        auc = metrics.set_index("model").loc[name, "roc_auc"]
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, ls="--", label="Random guess (AUC 0.500)")
    ax.set_title("How well each model separates defaulters (ROC)")
    ax.set_xlabel("Good customers wrongly flagged"); ax.set_ylabel("Defaulters caught")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out / "03_roc_curves.png"); plt.close(fig)

    # 4. Feature importance
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.feature, top.auc_drop, color=BLUE, height=0.65)
    ax.set_title("What drives the score (drop in AUC when a feature is shuffled)")
    ax.set_xlabel("AUC drop"); ax.grid(axis="y", visible=False)
    fig.savefig(out / "04_feature_importance.png"); plt.close(fig)

    # 5. Risk grades
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [f"Grade {g}\n{s:.0f}% of applicants" for g, s in zip(grades.grade, grades.pct_of_applications)]
    bars = ax.bar(labels, grades.pct_default, color=BLUE, width=0.6)
    _labels(ax, bars, lambda v: f"{v:.1f}%")
    ax.set_title("Actual default rate by risk grade (test set)")
    ax.set_ylabel("% defaulted"); ax.grid(axis="x", visible=False)
    fig.savefig(out / "05_risk_grades.png"); plt.close(fig)

    # 6. Profit vs approval rate
    fig, ax = plt.subplots(figsize=(8, 4))
    step = max(1, len(curve) // 2000)
    c = curve.iloc[::step]
    ax.plot(c.approval_rate, c.profit / 1e6, color=BLUE, lw=2)
    ax.scatter([best.approval_rate], [best.profit / 1e6], s=60, color=ORANGE, zorder=3,
               edgecolor="white", linewidth=2)
    ax.annotate(f"Best: approve {best.approval_rate:.0f}%\nprofit {best.profit / 1e6:,.1f}M",
                (best.approval_rate, best.profit / 1e6), xytext=(-60, -70),
                textcoords="offset points", fontsize=9, color=INK, ha="right",
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    ax.annotate(f"Approve everyone: {approve_all / 1e6:,.1f}M", (100, approve_all / 1e6),
                xytext=(-150, 10), textcoords="offset points", fontsize=9, color=INK_2)
    ax.set_title("Expected profit as more applicants are approved (lowest risk first)")
    ax.set_xlabel("% of applicants approved"); ax.set_ylabel("Profit (millions)")
    fig.savefig(out / "06_profit_vs_approval_rate.png"); plt.close(fig)

    # 7. Calibration: predicted vs actual default rate by decile
    best_name = metrics.sort_values("roc_auc").iloc[-1].model
    cal = pd.DataFrame({"p": preds[best_name], "y": y_te.to_numpy()})
    cal["bin"] = pd.qcut(cal.p.rank(method="first"), 10, labels=False)
    g = cal.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean")) * 100
    fig, ax = plt.subplots(figsize=(5.5, 5))
    lim = max(g.pred.max(), g.actual.max()) * 1.1
    ax.plot([0, lim], [0, lim], color=GRID, ls="--", lw=1.5, label="Perfect calibration")
    ax.plot(g.pred, g.actual, color=BLUE, lw=2, marker="o", ms=7, label=best_name)
    ax.set_title("Are predicted probabilities honest?")
    ax.set_xlabel("Predicted default rate (%)"); ax.set_ylabel("Actual default rate (%)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "07_calibration.png"); plt.close(fig)


# ============================================================================
# Findings
# ============================================================================
def write_findings(res, metrics, imp, grades, curve, best, approve_all, fair, best_name, out):
    o = res["a01_overview"].iloc[0]
    m = metrics.set_index("model")
    breakeven = PROFIT_MARGIN / (PROFIT_MARGIN + LOSS_GIVEN_DEFAULT)
    under = curve[curve.pd_cutoff <= breakeven]
    be = under.iloc[-1] if len(under) else curve.iloc[0]
    top5 = ", ".join(imp.feature.head(5))
    gA, gE = grades.iloc[0], grades.iloc[-1]
    lines = [
        "# Findings (auto-generated by src/run_analysis.py)", "",
        "## The portfolio",
        f"- Applications: {int(o.applications):,} | Default rate: {o.pct_default:.2f}% | "
        f"Avg loan: {o.avg_credit:,.0f} | Avg income: {o.avg_income:,.0f}",
        f"- {o.pct_no_bureau_record:.1f}% have no credit bureau record; "
        f"{o.pct_not_employed:.1f}% are pensioners or not employed", "",
        "## Model performance (20% held-out test set)",
    ]
    for name, r in m.iterrows():
        lines.append(f"- {name}: AUC {r.roc_auc:.3f} | Gini {r.gini:.3f} | KS {r.ks:.3f} | "
                     f"PR-AUC {r.pr_auc:.3f}")
    lines += [
        f"- Best model: **{best_name}**",
        f"- Without the 3 external scores, AUC falls from "
        f"{m.loc['Gradient boosting', 'roc_auc']:.3f} to "
        f"{m.loc['Gradient boosting (no external scores)', 'roc_auc']:.3f}",
        f"- Top 5 drivers: {top5}", "",
        "## Risk grades",
        f"- Grade A (safest {gA.pct_of_applications:.0f}%): {gA.pct_default:.1f}% default",
        f"- Grade E (riskiest {gE.pct_of_applications:.0f}%): {gE.pct_default:.1f}% default "
        f"({gE.pct_default / max(gA.pct_default, 0.01):.0f}x grade A)", "",
        "## Approval rule",
        f"- Assumptions: {PROFIT_MARGIN:.0%} profit on a repaid loan, "
        f"{LOSS_GIVEN_DEFAULT:.0%} loss on a defaulted loan "
        f"(break-even default probability {breakeven:.1%})",
        f"- Approve everyone: profit {approve_all:,.0f} on the test set",
        f"- Best rule: approve the lowest-risk {best.approval_rate:.1f}% "
        f"(predicted default probability <= {best.pd_cutoff:.1%})",
        f"- Profit {best.profit:,.0f} ({best.profit - approve_all:+,.0f} vs approving everyone); "
        f"default rate among approved {best.default_rate_approved:.2f}%",
        f"- Check without tuning on the test set: the break-even rule (approve if predicted "
        f"default probability <= {breakeven:.1%}) approves {be.approval_rate:.1f}% with profit "
        f"{be.profit:,.0f}. If this is close to the best rule, the model's probabilities can "
        f"be trusted for pricing.", "",
        "## Fairness check (gender is not a model input)",
    ]
    for _, r in fair.iterrows():
        lines.append(f"- {r.group} = {r.value}: approval {r.approval_rate:.1f}%, "
                     f"default if approved {r.default_rate_if_approved:.2f}%")
    lines += ["",
              "Note: profit figures depend on the margin and loss assumptions at the top of",
              "src/run_analysis.py. Age is a model input; check local lending rules before",
              "using age in real credit decisions."]
    (out / "findings.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=ROOT / "data" / "credit.db", type=Path)
    p.add_argument("--out", default=ROOT / "outputs", type=Path)
    a = p.parse_args()
    if not a.db.exists():
        raise SystemExit(f"{a.db} not found. Run: python src/load_data.py")

    print("Building features and running SQL analyses...")
    res, data = build_and_query(a.db, a.out / "tables")
    print(f"Training models on {len(data):,} applications...")
    fitted, preds, metrics, X_te, y_te = train_models(data)
    metrics.to_csv(a.out / "tables" / "model_metrics.csv", index=False)

    best_name = metrics.sort_values("roc_auc").iloc[-1].model
    best_pipe, best_p = fitted[best_name], preds[best_name]
    print(f"Explaining {best_name}...")
    imp = importance(best_pipe, X_te, y_te)
    imp.to_csv(a.out / "tables" / "feature_importance.csv", index=False)

    credit = X_te["credit_amount"]
    grades = risk_grades(best_p, y_te, credit)
    grades.to_csv(a.out / "tables" / "risk_grades.csv", index=False)
    curve, best = profit_curve(best_p, y_te, credit)
    approve_all = float(curve.profit.iloc[-1])
    test_rows = data.loc[X_te.index, ["gender", "age_years", "is_default"]]
    fair = fairness(best_p, best.pd_cutoff, test_rows)
    fair.to_csv(a.out / "tables" / "fairness_check.csv", index=False)

    # scored test set, for the dashboard
    pd.DataFrame({"loan_id": data.loc[X_te.index, "loan_id"], "is_default": y_te,
                  "predicted_pd": best_p, "credit_amount": credit}
                 ).to_csv(a.out / "tables" / "scored_test_set.csv", index=False)
    joblib.dump(best_pipe, a.out / "credit_model.joblib")

    print("Drawing charts...")
    make_charts(res, metrics, preds, y_te, imp, grades, curve, best, approve_all,
                a.out / "charts")
    write_findings(res, metrics, imp, grades, curve, best, approve_all, fair, best_name, a.out)
    print(f"\nDone. Results in {a.out}")


if __name__ == "__main__":
    main()

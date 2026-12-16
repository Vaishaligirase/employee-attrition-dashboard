import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Employee Attrition Risk", page_icon="📊", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
NON_FEATURES = ["Attrition", "EmployeeID", "AttritionProb", "RiskCategory", "TopReasons"]
CATEGORIES = ["Low", "Medium", "High"]


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE, "employee_risk_scores.csv"))
    df["RiskCategory"] = pd.Categorical(df["RiskCategory"], categories=CATEGORIES, ordered=True)
    return df


@st.cache_resource
def load_model():
    pipe, cols = joblib.load(os.path.join(BASE, "attrition_model.pkl"))
    return pipe, cols


def add_engineered(d):
    d = d.copy()
    d["IncomePerExpYear"] = d["MonthlyIncome"] / (d["TotalWorkingYears"] + 1)
    d["PromotionDelayFlag"] = (d["YearsSinceLastPromotion"] >= 3).astype(int)
    d["EngagementScore"] = d[
        ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
         "JobInvolvement", "WorkLifeBalance"]
    ].mean(axis=1)
    d["WorkloadStressFlag"] = ((d["OverTime"] == "Yes") & (d["WorkLifeBalance"] <= 2)).astype(int)
    return d


def to_model_input(raw_rows, model_cols):
    X = raw_rows.drop(columns=[c for c in NON_FEATURES if c in raw_rows.columns])
    X = add_engineered(X)
    X = pd.get_dummies(X, dtype=int)
    return X.reindex(columns=model_cols, fill_value=0)


def risk_category(p):
    if p <= 0.30:
        return "Low"
    if p <= 0.60:
        return "Medium"
    return "High"


# ------------------------------------------------------------------- app
def main():
    df = load_data()
    pipe, model_cols = load_model()

    st.sidebar.title("📊 Attrition Risk")
    page = st.sidebar.radio(
        "Go to",
        ["Risk Dashboard", "Employee Risk Profile", "Department & Role View", "Explainability & What-if"],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")
    depts = sorted(df["Department"].unique())
    sel_depts = st.sidebar.multiselect("Department", depts, default=depts)
    roles = sorted(df[df["Department"].isin(sel_depts)]["JobRole"].unique())
    sel_roles = st.sidebar.multiselect("Job role", roles, default=roles)
    threshold = st.sidebar.slider("Risk threshold", 0.0, 1.0, 0.60, 0.05,
                                  help="Employees with a risk score at or above this value are flagged.")

    f = df[df["Department"].isin(sel_depts) & df["JobRole"].isin(sel_roles)]
    if f.empty:
        st.warning("No employees match the selected filters.")
        return

    # ------------------------------------------------ page 1: dashboard
    if page == "Risk Dashboard":
        st.title("Attrition Risk Dashboard")
        flagged = f[f["AttritionProb"] >= threshold]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Employees", f"{len(f):,}")
        c2.metric("High risk (>60%)", int((f["RiskCategory"] == "High").sum()))
        c3.metric(f"Above threshold ({threshold:.0%})", len(flagged))
        c4.metric("Average risk score", f"{f['AttritionProb'].mean():.1%}")

        left, right = st.columns(2)
        with left:
            st.subheader("Risk category distribution")
            counts = f["RiskCategory"].value_counts().reindex(CATEGORIES).fillna(0)
            st.bar_chart(counts)
        with right:
            st.subheader("Risk score distribution")
            hist, edges = np.histogram(f["AttritionProb"], bins=10, range=(0, 1))
            labels = [f"{int(e * 100)}-{int(e * 100) + 10}%" for e in edges[:-1]]
            st.bar_chart(pd.Series(hist, index=labels))

        st.subheader(f"Employees at or above {threshold:.0%} risk")
        show = flagged.sort_values("AttritionProb", ascending=False)[
            ["EmployeeID", "Department", "JobRole", "AttritionProb", "RiskCategory", "TopReasons"]
        ].rename(columns={"AttritionProb": "RiskScore"})
        st.dataframe(show, use_container_width=True, hide_index=True,
                     column_config={"RiskScore": st.column_config.ProgressColumn(
                         "RiskScore", min_value=0.0, max_value=1.0, format="%.2f")})
        st.caption(
            "Scores come from a Random Forest trained with SMOTE and are cross-validated "
            "(each employee is scored by a model that did not see them). SMOTE pushes scores "
            "slightly upward, so use them mainly to rank employees, not as exact probabilities."
        )

    # ------------------------------------------- page 2: employee profile
    elif page == "Employee Risk Profile":
        st.title("Employee Risk Profile")
        ids = sorted(f["EmployeeID"].tolist())
        emp_id = st.selectbox("Employee ID", ids)
        row = f[f["EmployeeID"] == emp_id].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Attrition probability", f"{row['AttritionProb']:.1%}")
        c2.metric("Risk category", str(row["RiskCategory"]))
        c3.metric("Department", row["Department"])
        c4.metric("Job role", row["JobRole"])
        st.progress(float(min(max(row["AttritionProb"], 0), 1)))

        dept_avg = df[df["Department"] == row["Department"]]["AttritionProb"].mean()
        st.caption(f"Average risk in {row['Department']}: {dept_avg:.1%}")

        st.subheader("Key contributing factors")
        for reason in str(row["TopReasons"]).split(", "):
            st.markdown(f"- {reason}")

        st.subheader("Employee details")
        detail_cols = ["Age", "MaritalStatus", "OverTime", "BusinessTravel", "MonthlyIncome",
                       "JobLevel", "StockOptionLevel", "YearsAtCompany", "YearsSinceLastPromotion",
                       "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "JobInvolvement"]
        details = pd.DataFrame({"Value": row[detail_cols].astype(str)})
        st.dataframe(details, use_container_width=True)

    # ---------------------------------------- page 3: department & role
    elif page == "Department & Role View":
        st.title("Department & Role Risk View")

        def summarize(by):
            g = f.groupby(by, observed=True).agg(
                Employees=("EmployeeID", "count"),
                AvgRisk=("AttritionProb", "mean"),
                HighRisk=("RiskCategory", lambda s: int((s == "High").sum())),
                ActualAttritionPct=("Attrition", "mean"),
            )
            g["HighRiskPct"] = g["HighRisk"] / g["Employees"]
            g["AvgRisk"] = (g["AvgRisk"] * 100).round(1)
            g["HighRiskPct"] = (g["HighRiskPct"] * 100).round(1)
            g["ActualAttritionPct"] = (g["ActualAttritionPct"] * 100).round(1)
            return g.sort_values("AvgRisk", ascending=False)

        st.subheader("By department")
        dept = summarize("Department")
        st.dataframe(dept, use_container_width=True)
        st.bar_chart(dept["AvgRisk"])

        st.subheader("By job role")
        role = summarize("JobRole")
        st.dataframe(role, use_container_width=True)
        st.bar_chart(role["AvgRisk"])
        st.caption("AvgRisk and HighRiskPct are model scores (%). ActualAttritionPct is what really happened in the data.")

    # ------------------------------------ page 4: explainability + what-if
    else:
        st.title("Explainability & What-if")

        st.subheader("Top 15 features driving attrition risk")
        importances = pd.Series(pipe.named_steps["model"].feature_importances_, index=model_cols)
        st.bar_chart(importances.sort_values(ascending=False).head(15))
        st.caption("Feature importance shows what the model relies on. It shows association, not proof of cause.")

        st.markdown("---")
        st.subheader("What-if scenario")
        ids = sorted(f["EmployeeID"].tolist())
        emp_id = st.selectbox("Employee ID", ids, key="whatif_emp")
        row = f[f["EmployeeID"] == emp_id].iloc[0]
        st.write(f"**{row['JobRole']}**, {row['Department']}")

        k = f"_{emp_id}"
        c1, c2, c3 = st.columns(3)
        with c1:
            overtime = st.selectbox("OverTime", ["Yes", "No"],
                                    index=0 if row["OverTime"] == "Yes" else 1, key="ot" + k)
            job_sat = st.slider("JobSatisfaction", 1, 4, int(row["JobSatisfaction"]), key="js" + k)
            env_sat = st.slider("EnvironmentSatisfaction", 1, 4, int(row["EnvironmentSatisfaction"]), key="es" + k)
        with c2:
            wlb = st.slider("WorkLifeBalance", 1, 4, int(row["WorkLifeBalance"]), key="wl" + k)
            stock = st.slider("StockOptionLevel", 0, 3, int(row["StockOptionLevel"]), key="so" + k)
            promo = st.slider("YearsSinceLastPromotion", 0, 15, int(min(row["YearsSinceLastPromotion"], 15)), key="yp" + k)
        with c3:
            income = st.number_input("MonthlyIncome", min_value=1000, max_value=25000, step=500,
                                     value=int(min(max(row["MonthlyIncome"], 1000), 25000)), key="mi" + k)

        base_row = pd.DataFrame([row.drop(labels=["RiskCategory", "TopReasons", "AttritionProb"], errors="ignore")])
        new_row = base_row.copy()
        new_row["OverTime"] = overtime
        new_row["JobSatisfaction"] = job_sat
        new_row["EnvironmentSatisfaction"] = env_sat
        new_row["WorkLifeBalance"] = wlb
        new_row["StockOptionLevel"] = stock
        new_row["YearsSinceLastPromotion"] = promo
        new_row["MonthlyIncome"] = income

        base_p = float(pipe.predict_proba(to_model_input(base_row, model_cols))[0, 1])
        new_p = float(pipe.predict_proba(to_model_input(new_row, model_cols))[0, 1])

        m1, m2, m3 = st.columns(3)
        m1.metric("Current model score", f"{base_p:.1%}", risk_category(base_p))
        m2.metric("Scenario score", f"{new_p:.1%}", f"{(new_p - base_p) * 100:+.1f} pts", delta_color="inverse")
        m3.metric("Scenario risk category", risk_category(new_p))
        st.caption(
            "What-if scores come from the final model trained on all employees, so they can differ from "
            "the cross-validated scores on the other pages. Compare the two scores here with each other."
        )


main()

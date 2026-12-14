import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, f1_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Campus Pulse", layout="wide")

FEATURES = ["attendance_pct", "attendance_change_3wk", "internal_marks", "assignment_pct"]
FEATURE_LABELS = {
    "attendance_pct": "Attendance %",
    "attendance_change_3wk": "Attendance change (last 3 weeks)",
    "internal_marks": "Internal marks",
    "assignment_pct": "Assignments submitted %",
}
REQUIRED = ["student_id", "name", "department", "semester"] + FEATURES


# ---------- data ----------
@st.cache_data
def make_sample_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    attendance = np.clip(rng.normal(78, 14, n), 30, 100)
    change = np.clip(rng.normal(-2, 8, n), -35, 15)
    marks = np.clip(0.4 * attendance + rng.normal(30, 12, n), 5, 100)
    assignments = np.clip(0.5 * attendance + rng.normal(40, 15, n), 0, 100)
    score = (
        (75 - attendance) * 0.04
        + (-change) * 0.05
        + (50 - marks) * 0.05
        + (60 - assignments) * 0.03
        + rng.normal(0, 0.6, n)
    )
    at_risk = (score > 0.6).astype(int)
    return pd.DataFrame(
        {
            "student_id": [f"S{1000 + i}" for i in range(n)],
            "name": [f"Student {i + 1}" for i in range(n)],
            "department": rng.choice(["CSE", "ECE", "ME", "CE"], n),
            "semester": rng.choice([2, 4, 6], n),
            "attendance_pct": attendance.round(1),
            "attendance_change_3wk": change.round(1),
            "internal_marks": marks.round(1),
            "assignment_pct": assignments.round(1),
            "at_risk": at_risk,
        }
    )


@st.cache_resource
def train_model(train_df):
    X, y = train_df[FEATURES], train_df["at_risk"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=0
    ).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "Precision": precision_score(y_te, pred, zero_division=0),
        "Recall": recall_score(y_te, pred, zero_division=0),
        "F1": f1_score(y_te, pred, zero_division=0),
    }
    return model, metrics


def risk_category(p):
    return "High" if p >= 0.7 else "Medium" if p >= 0.4 else "Low"


def explain(row, ref):
    """Plain-language reasons: features worse than the class average, ranked by importance-weighted gap."""
    reasons = []
    for f in FEATURES:
        std = ref[f].std() or 1
        gap = (ref[f].mean() - row[f]) / std  # positive = worse than average
        reasons.append((gap * importances[f], f, gap))
    reasons.sort(reverse=True)
    out = []
    for _, f, gap in reasons[:3]:
        if gap > 0.3:
            out.append(f"{FEATURE_LABELS[f]} is {row[f]:.1f}, below the average of {ref[f].mean():.1f}")
    return out or ["No major warning signs compared to the group average"]


# ---------- sidebar ----------
st.title("Campus Pulse")
st.caption("Early warning dashboard for student academic risk. Decision support only, not a guaranteed outcome.")

with st.sidebar:
    st.header("Data")
    upload = st.file_uploader("Upload CSV (optional)", type="csv")
    st.caption("Required columns: " + ", ".join(REQUIRED) + ". Add an at_risk column (0/1) to train on your own data.")

sample = make_sample_data()
data, train_df = sample.copy(), sample

if upload is not None:
    uploaded = pd.read_csv(upload)
    missing = [c for c in REQUIRED if c not in uploaded.columns]
    if missing:
        st.error("CSV is missing columns: " + ", ".join(missing))
        st.stop()
    data = uploaded
    if "at_risk" in uploaded.columns:
        train_df = uploaded
    st.sidebar.success(f"Loaded {len(uploaded)} students")
else:
    st.sidebar.info("Using synthetic sample data")

model, metrics = train_model(train_df)
importances = dict(zip(FEATURES, model.feature_importances_))

data = data.copy()
data["risk_score"] = model.predict_proba(data[FEATURES])[:, 1].round(2)
data["risk_level"] = data["risk_score"].apply(risk_category)

with st.sidebar:
    st.header("Filters")
    depts = st.multiselect("Department", sorted(data["department"].unique()), default=sorted(data["department"].unique()))
    sems = st.multiselect("Semester", sorted(data["semester"].unique()), default=sorted(data["semester"].unique()))

view = data[data["department"].isin(depts) & data["semester"].isin(sems)]
COLORS = {"Low": "#2E8B57", "Medium": "#E0A800", "High": "#C0392B"}

tab1, tab2 = st.tabs(["Overview", "Student detail"])

# ---------- overview ----------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(view))
    c2.metric("High risk", int((view["risk_level"] == "High").sum()))
    c3.metric("Medium risk", int((view["risk_level"] == "Medium").sum()))
    c4.metric("Avg attendance", f"{view['attendance_pct'].mean():.1f}%")

    left, right = st.columns(2)
    counts = view["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).reset_index()
    counts.columns = ["risk_level", "students"]
    left.plotly_chart(
        px.bar(counts, x="risk_level", y="students", color="risk_level", color_discrete_map=COLORS,
               title="Risk distribution").update_layout(showlegend=False),
        width="stretch",
    )
    by_dept = view.groupby("department")["risk_score"].mean().reset_index()
    right.plotly_chart(
        px.bar(by_dept, x="department", y="risk_score", title="Average risk score by department"),
        width="stretch",
    )

    st.subheader("Students ranked by risk")
    st.dataframe(
        view.sort_values("risk_score", ascending=False)[
            ["student_id", "name", "department", "semester"] + FEATURES + ["risk_score", "risk_level"]
        ],
        width="stretch",
        hide_index=True,
    )

    with st.expander("Model quality (held-out test set)"):
        st.write(pd.DataFrame(metrics, index=["score"]).round(2))
        st.caption("Trained on synthetic data unless your CSV includes an at_risk column.")

# ---------- student detail ----------
with tab2:
    if view.empty:
        st.info("No students match the current filters.")
    else:
        labels = view["student_id"] + " - " + view["name"]
        choice = st.selectbox("Select a student", labels)
        s = view[view["student_id"] == choice.split(" - ")[0]].iloc[0]

        a, b = st.columns([1, 2])
        a.metric("Risk score", f"{s['risk_score']:.2f}")
        a.markdown(f"**Risk level:** {s['risk_level']}")
        a.markdown(f"**Department:** {s['department']}  \n**Semester:** {s['semester']}")

        b.subheader("Why this student is flagged")
        for r in explain(s, data):
            b.write("- " + r)

        compare = pd.DataFrame(
            {
                "Metric": [FEATURE_LABELS[f] for f in FEATURES],
                "Student": [s[f] for f in FEATURES],
                "Group average": [round(data[f].mean(), 1) for f in FEATURES],
            }
        ).melt(id_vars="Metric", var_name="Who", value_name="Value")
        st.plotly_chart(
            px.bar(compare, x="Metric", y="Value", color="Who", barmode="group",
                   title="Student vs group average"),
            width="stretch",
        )

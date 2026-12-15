"""
JOB ACCEPTANCE PREDICTION DASHBOARD

Tabs:
  Overview            - the 7 KPIs
  Train vs Test       - how the data was split
  Feature Explorer    - look at one feature at a time
  Model Performance   - how good the model is
  Analyst Tasks       - the analyst charts from the project brief
  Candidate Results   - the predicted chance of placement for EVERY candidate
  Predict New Data    - upload a CSV (or fill a form) to predict future candidates
  Data                - browse and download the data

Run it with:   streamlit run job_placement.py
"""

# ----------------------------------------------------------------------
# STEP 1: Imports and settings
# ----------------------------------------------------------------------
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px          # easy interactive charts
import plotly.graph_objects as go    # used for the ROC curve
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

st.set_page_config(page_title="Job Acceptance Dashboard", layout="wide")

# The data file sits in the same folder as this script
DATA_FILE = Path(__file__).parent / "cleaned_job_placement.csv"

# Order we want categories to appear in charts (otherwise they are alphabetical)
LEVELS = ["Low", "Medium", "High"]
CATEGORY_ORDER = {
    "experience_category": ["Fresher", "Junior", "Senior"],
    "company_tier": ["Tier 1", "Tier 2", "Tier 3"],
    "academic_band": LEVELS,
    "skill_match_level": LEVELS,
    "interview_category": LEVELS,
    "competition_level": LEVELS,
    "probability_band": LEVELS,
}

# Colours used everywhere so the charts feel consistent
STATUS_COLORS = {"Placed": "#2E8B57", "Not Placed": "#D9534F"}
SPLIT_COLORS = {"Training": "#3B6FB6", "Testing": "#F0A030"}
RISK_COLORS = {"High risk": "#D9534F", "Medium risk": "#F0A030",
               "Low risk": "#2E8B57"}

# The dataset description says age and gender should not be deciding factors,
# so the model does NOT use them by default. Change to True to use them.
USE_GENDER_AND_AGE = False

# The columns the model is allowed to learn from.
NUMBER_COLUMNS = ["ssc_percentage", "hsc_percentage", "degree_percentage",
                  "technical_score", "aptitude_score", "communication_score",
                  "skills_match_percentage", "previous_ctc_lpa",
                  "expected_ctc_lpa"]
COUNT_COLUMNS = ["certifications_count", "notice_period_days",
                 "years_of_experience", "employment_gap_months"]
RANKED_COLUMNS = ["company_tier", "competition_level"]   # have a natural order
TEXT_COLUMNS = ["degree_specialization", "internship_experience",
                "career_switch_willingness", "relevant_experience",
                "job_role_match", "bond_requirement", "layoff_history",
                "relocation_willingness"]
if USE_GENDER_AND_AGE:
    COUNT_COLUMNS = ["age_years"] + COUNT_COLUMNS
    TEXT_COLUMNS = ["gender"] + TEXT_COLUMNS

# Every column a new candidate needs (used for the upload and the form)
MODEL_COLUMNS = NUMBER_COLUMNS + COUNT_COLUMNS + RANKED_COLUMNS + TEXT_COLUMNS
RANKED_VALUES = {"company_tier": ["Tier 3", "Tier 2", "Tier 1"],
                 "competition_level": LEVELS}

# Risk groups, based on the predicted chance of placement
RISK_NAMES = {"Low": "High risk", "Medium": "Medium risk", "High": "Low risk"}


# Small helpers so the rest of the code stays short ----------------------
def show_chart(fig):
    """Display a Plotly chart (works on old and new Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_table(data, **kwargs):
    """Display a table (works on old and new Streamlit versions)."""
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kwargs)


def is_continuous(series):
    """True for columns with many different numbers (like scores)."""
    return pd.api.types.is_numeric_dtype(series) and series.nunique() > 15


def placement_rate_by(frame, column):
    """Table: for each value in `column`, what % of candidates got placed?"""
    table = frame.groupby(column, observed=True)["placed"].agg(
        rate="mean", candidates="size")
    table["rate"] = table["rate"] * 100
    if column in CATEGORY_ORDER:                      # put in a sensible order
        wanted = [c for c in CATEGORY_ORDER[column] if c in table.index]
        table = table.reindex(wanted)
    return table.reset_index()


def placement_rate_chart(frame, column, title, color="#3B6FB6"):
    """Bar chart of placement rate, with a red line for the overall rate."""
    table = placement_rate_by(frame, column)
    table[column] = table[column].astype(str)
    fig = px.bar(table, x=column, y="rate", title=title,
                 hover_data=["candidates"],
                 text=table["rate"].round(1).astype(str) + "%")
    fig.update_traces(marker_color=color, textposition="outside")
    fig.add_hline(y=frame["placed"].mean() * 100, line_dash="dash",
                  line_color="red", annotation_text="overall")
    fig.update_xaxes(type="category")
    fig.update_yaxes(title="Placement rate (%)", range=[0, 105])
    return fig


def average_chart(frame, group_by, value, title):
    """Bar chart of the average of `value` for each group."""
    table = frame.groupby(group_by, observed=True)[value].mean()
    if group_by in CATEGORY_ORDER:
        table = table.reindex([c for c in CATEGORY_ORDER[group_by]
                               if c in table.index])
    table = table.reset_index()
    fig = px.bar(table, x=group_by, y=value, title=title,
                 text=table[value].round(1))
    fig.update_traces(marker_color="#3B6FB6", textposition="outside")
    fig.update_xaxes(type="category")
    return fig


# ----------------------------------------------------------------------
# STEP 2: Load the data
# ----------------------------------------------------------------------
# @st.cache_data means "remember the result" so the file is not re-read
# every time you click something.
@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


df = load_data()


# ----------------------------------------------------------------------
# STEP 3: Split into TRAINING and TESTING sets
# ----------------------------------------------------------------------
# Training set = the examples the model learns from.
# Testing set  = examples hidden from the model, used to check it honestly.
# stratify keeps the same % of placed candidates in both sets.
@st.cache_data
def get_split_rows(test_size, seed):
    train_rows, test_rows = train_test_split(
        df.index, test_size=test_size, random_state=seed,
        stratify=df["placed"])
    return train_rows, test_rows


# ----------------------------------------------------------------------
# STEP 4: Train a simple model (logistic regression)
# ----------------------------------------------------------------------
# cache_resource keeps the trained model in memory (cache_data is for tables).
@st.cache_resource
def train_model(test_size, seed):
    train_rows, test_rows = get_split_rows(test_size, seed)

    # Inputs (X) and the answer we want to predict (y: 1 = placed, 0 = not)
    X = df[MODEL_COLUMNS]
    y = df["placed"]

    # Prepare each kind of column the way a model needs it
    prepare = ColumnTransformer([
        # scores: fill gaps with the median, squash to a 0-1 range
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                              ("scale", MinMaxScaler())]), NUMBER_COLUMNS),
        # counts: just fill gaps
        ("counts", SimpleImputer(strategy="most_frequent"), COUNT_COLUMNS),
        # ranked text (Tier 3 < Tier 2 < Tier 1): turn into 0,1,2
        ("ranked", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(categories=[RANKED_VALUES["company_tier"],
                                                  RANKED_VALUES["competition_level"]])),
            ("scale", MinMaxScaler())]), RANKED_COLUMNS),
        # other text: one yes/no column per option ("one-hot")
        ("text", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))]), TEXT_COLUMNS),
    ], sparse_threshold=0)       # always give back a normal table of numbers
    model = Pipeline([("prepare", prepare),
                      ("model", LogisticRegression(max_iter=5000))])

    # LEARN from the training rows only
    model.fit(X.loc[train_rows], y.loc[train_rows])

    # Which features matter most? (bigger absolute weight = stronger effect)
    weights = pd.DataFrame({
        "feature": model.named_steps["prepare"].get_feature_names_out(),
        "weight": model.named_steps["model"].coef_[0]})
    weights = weights.sort_values("weight", key=abs, ascending=False)

    # The "average candidate" (used later to explain a single prediction)
    average_row = model.named_steps["prepare"].transform(X.loc[train_rows]).mean(axis=0)

    # Predicted probability of "placed" for every row in each set
    return {
        "model": model,
        "average_row": average_row,
        "train_actual": y.loc[train_rows].to_numpy(),
        "test_actual": y.loc[test_rows].to_numpy(),
        "train_prob": model.predict_proba(X.loc[train_rows])[:, 1],
        "test_prob": model.predict_proba(X.loc[test_rows])[:, 1],
        "weights": weights,
    }


def score_model(actual, probability, threshold):
    """Turn probabilities into Placed / Not Placed and measure how good they are."""
    guess = (probability >= threshold).astype(int)
    return {"Accuracy": accuracy_score(actual, guess),
            "Precision": precision_score(actual, guess, zero_division=0),
            "Recall": recall_score(actual, guess, zero_division=0),
            "F1": f1_score(actual, guess, zero_division=0),
            "ROC-AUC": roc_auc_score(actual, probability)}


# ----------------------------------------------------------------------
# STEP 4b: Helpers for predicting and explaining single candidates
# ----------------------------------------------------------------------
def risk_level(probability):
    """Turn a probability (0 to 1) into High / Medium / Low risk."""
    return pd.cut(probability, bins=[0, 0.30, 0.60, 1.0], include_lowest=True,
                  labels=["High risk", "Medium risk", "Low risk"]).astype(str)


def decision_text(probability):
    """The model's yes/no answer when the chance is 50% or more."""
    return np.where(np.asarray(probability) >= 0.5,
                    "Likely placed", "Likely not placed")


def pretty_feature_name(name):
    """'text__layoff_history_Yes' becomes 'layoff_history = Yes'."""
    name = name.split("__", 1)[1]
    for column in TEXT_COLUMNS:
        if name.startswith(column + "_"):
            return f"{column} = {name[len(column) + 1:]}"
    return name


def explain_candidate(result, candidate, top_n=5):
    """Which features push this candidate's chance up or down,
    compared with the average candidate?"""
    model = result["model"]
    prepare = model.named_steps["prepare"]
    row = np.asarray(prepare.transform(candidate))[0]
    effect = (row - result["average_row"]) * model.named_steps["model"].coef_[0]
    table = pd.DataFrame({
        "factor": [pretty_feature_name(n) for n in prepare.get_feature_names_out()],
        "effect": effect})
    up = table.sort_values("effect", ascending=False).head(top_n)
    down = table.sort_values("effect").head(top_n)
    shown = pd.concat([up, down])
    shown = shown[shown["effect"].abs() > 0.01].drop_duplicates("factor")
    return shown.sort_values("effect")


def show_explanation(result, candidate):
    """Bar chart: green = raises the chance of placement, red = lowers it."""
    table = explain_candidate(result, candidate)
    fig = px.bar(table, x="effect", y="factor", orientation="h",
                 title="Why this score? (green raises the chance, red lowers it)")
    fig.update_traces(marker_color=np.where(table["effect"] >= 0, "#2E8B57", "#D9534F"))
    fig.update_xaxes(title="Push on the chance of placement (compared with an average candidate)")
    fig.update_yaxes(title="")
    show_chart(fig)


def clean_new_data(raw):
    """Apply the same cleaning as the training data.
    Returns the cleaned table, a list of errors and a list of warnings."""
    errors, warnings = [], []

    missing = [c for c in MODEL_COLUMNS if c not in raw.columns]
    if missing:
        errors.append("These columns are missing from your file: " + ", ".join(missing))
        return None, errors, warnings

    data = raw[MODEL_COLUMNS].copy()

    # Text columns: remove extra spaces and use Title Case (same as training)
    for column in RANKED_COLUMNS + TEXT_COLUMNS:
        text = data[column].astype("string").str.strip().str.title()
        data[column] = text.astype(object).where(text.notna(), np.nan)

    # Number columns: anything that is not a number becomes empty
    for column in NUMBER_COLUMNS + COUNT_COLUMNS:
        converted = pd.to_numeric(data[column], errors="coerce")
        bad = int(converted.isna().sum() - data[column].isna().sum())
        if bad:
            warnings.append(f"{bad} value(s) in '{column}' are not numbers and "
                            "were treated as empty.")
        data[column] = converted

    # Ranked columns must use exactly the known values
    for column, allowed in RANKED_VALUES.items():
        wrong = sorted(set(data[column].dropna()) - set(allowed))
        if wrong:
            errors.append(f"'{column}' can only be {allowed}. Found: {wrong}")

    # Text columns with a new value: the model will simply ignore it
    for column in TEXT_COLUMNS:
        new_values = sorted(set(data[column].dropna()) - set(df[column].dropna()))
        if new_values:
            warnings.append(f"'{column}' has new value(s) {new_values} that the "
                            "model has never seen. They will be ignored.")

    empty = int(data.isna().sum().sum())
    if empty:
        warnings.append(f"{empty} empty cell(s) will be filled with a typical "
                        "value by the model.")
    return data, errors, warnings


def predict_table(result, data, original):
    """Add the probability, risk level and decision to the uploaded table."""
    probability = result["model"].predict_proba(data)[:, 1]
    output = original.copy()
    output.insert(0, "candidate_no", range(1, len(output) + 1))
    output["placement_probability_%"] = (probability * 100).round(1)
    output["risk_level"] = risk_level(probability)
    output["prediction"] = decision_text(probability)
    return output


# ----------------------------------------------------------------------
# STEP 5: Sidebar controls
# ----------------------------------------------------------------------
st.sidebar.header("Controls")

st.sidebar.subheader("1. Train / test split")
test_size = st.sidebar.slider("Share of data used for testing", 0.10, 0.40, 0.20, 0.05)
seed = int(st.sidebar.number_input("Random seed (keeps the split repeatable)",
                                   0, 9999, 42))

train_rows, test_rows = get_split_rows(test_size, seed)
train_df = df.loc[train_rows]
test_df = df.loc[test_rows]

view = st.sidebar.radio("2. Data shown in Overview and Analyst Tasks",
                        ["All data", "Training set", "Testing set"])

st.sidebar.subheader("3. Filters")


def pick(label, column):
    """A multi-select box that starts with everything ticked."""
    options = CATEGORY_ORDER.get(column, sorted(df[column].dropna().unique()))
    options = [o for o in options if o in set(df[column])]
    return st.sidebar.multiselect(label, options, default=options)


chosen_experience = pick("Experience", "experience_category")
chosen_tier = pick("Company tier", "company_tier")
chosen_competition = pick("Competition level", "competition_level")
chosen_gender = pick("Gender", "gender")


def apply_filters(frame):
    keep = (frame["experience_category"].isin(chosen_experience)
            & frame["company_tier"].isin(chosen_tier)
            & frame["competition_level"].isin(chosen_competition)
            & frame["gender"].isin(chosen_gender))
    return frame[keep]


# Filtered versions of each dataset
all_f = apply_filters(df)
train_f = apply_filters(train_df)
test_f = apply_filters(test_df)
current = {"All data": all_f, "Training set": train_f, "Testing set": test_f}[view]

st.title("Job Acceptance Prediction Dashboard")
st.caption(f"Showing **{view}**: {len(current):,} candidates after filters "
           f"(training {len(train_f):,} | testing {len(test_f):,})")

if current.empty:
    st.warning("No candidates match the filters. Tick more options in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------
# STEP 6: The tabs
# ----------------------------------------------------------------------
(tab_overview, tab_split, tab_feature, tab_model, tab_analyst,
 tab_candidates, tab_predict, tab_data) = st.tabs(
    ["Overview", "Train vs Test", "Feature Explorer", "Model Performance",
     "Analyst Tasks", "Candidate Results", "Predict New Data", "Data"])

# ---------------- Overview ----------------
with tab_overview:
    st.subheader("Key numbers")
    rate = current["placed"].mean() * 100

    row1 = st.columns(4)
    row1[0].metric("Total Candidates", f"{len(current):,}")
    row1[1].metric("Placement Rate", f"{rate:.1f}%")
    row1[2].metric("Job Acceptance Rate", f"{rate:.1f}%")
    row1[3].metric("Offer Dropout Rate", f"{100 - rate:.1f}%")

    row2 = st.columns(3)
    row2[0].metric("Average Interview Score", f"{current['interview_avg'].mean():.1f}")
    row2[1].metric("Average Skills Match %",
                   f"{current['skills_match_percentage'].mean():.1f}%")
    row2[2].metric("High-Risk Candidate %",
                   f"{(current['probability_band'] == 'Low').mean() * 100:.1f}%")

    st.info("**In plain English:** *Placed* means the candidate accepted a job. "
            "*Not Placed* is counted as an offer dropout. *High-risk* candidates "
            "are those whose predicted chance of placement is low.")

# ---------------- Train vs Test ----------------
with tab_split:
    st.subheader("Training data and testing data, side by side")
    st.info("**Why split the data?** The model learns from the *training* set. "
            "We then check it on the *testing* set, which it has never seen. "
            "If the two sets look alike, the check is fair.")

    summary = pd.DataFrame({
        "Set": ["Training", "Testing"],
        "Rows": [len(train_f), len(test_f)],
        "Placed": [int(train_f["placed"].sum()), int(test_f["placed"].sum())],
        "Not placed": [int((train_f["placed"] == 0).sum()),
                       int((test_f["placed"] == 0).sum())],
        "Placement rate %": [train_f["placed"].mean() * 100,
                             test_f["placed"].mean() * 100],
        "Avg interview score": [train_f["interview_avg"].mean(),
                                test_f["interview_avg"].mean()],
        "Avg skills match %": [train_f["skills_match_percentage"].mean(),
                               test_f["skills_match_percentage"].mean()],
    }).round(2)
    show_table(summary, hide_index=True)

    left, right = st.columns(2)
    for column, name, frame in [(left, "Training", train_f), (right, "Testing", test_f)]:
        with column:
            counts = frame["status"].value_counts().reset_index()
            counts.columns = ["status", "count"]
            fig = px.pie(counts, names="status", values="count", hole=0.5,
                         color="status", color_discrete_map=STATUS_COLORS,
                         title=f"{name} set: placed vs not placed")
            show_chart(fig)

    st.markdown("**Do the two sets have similar averages?**")
    rows = []
    for col in df.columns:
        if is_continuous(df[col]) and col not in ("placed", "placement_score"):
            spread = train_f[col].std()
            rows.append({
                "feature": col,
                "training average": train_f[col].mean(),
                "testing average": test_f[col].mean(),
                # difference measured in "standard deviations"
                "difference": (test_f[col].mean() - train_f[col].mean()) / spread
                if spread else 0.0})
    similarity = pd.DataFrame(rows).round(3).sort_values(
        "difference", key=abs, ascending=False)
    show_table(similarity, hide_index=True)
    st.caption("A difference close to 0 (say between -0.05 and 0.05) means the "
               "two sets are very similar.")

# ---------------- Feature Explorer ----------------
with tab_feature:
    st.subheader("Look at one feature at a time")
    st.info("Pick a feature (a column such as *technical_score*) and see how it "
            "is distributed and how it relates to getting placed.")

    feature_groups = {
        "Academic": ["ssc_percentage", "hsc_percentage", "degree_percentage",
                     "academic_avg", "academic_band", "degree_specialization"],
        "Interview and skills": ["technical_score", "aptitude_score",
                                 "communication_score", "interview_avg",
                                 "interview_category", "skills_match_percentage",
                                 "skill_match_level", "certifications_count"],
        "Experience and pay": ["years_of_experience", "experience_category",
                               "relevant_experience", "internship_experience",
                               "previous_ctc_lpa", "expected_ctc_lpa",
                               "employment_gap_months", "layoff_history"],
        "Job and preferences": ["company_tier", "competition_level",
                                "job_role_match", "bond_requirement",
                                "notice_period_days",
                                "career_switch_willingness",
                                "relocation_willingness"],
        "Personal": ["age_years", "gender"],
    }
    c1, c2, c3 = st.columns([1, 1, 2])
    group = c1.selectbox("Feature group", list(feature_groups))
    feature = c2.selectbox("Feature", feature_groups[group])
    which = c3.radio("Data to show",
                     ["Training set", "Testing set", "Both side by side"],
                     horizontal=True)

    def draw_feature(frame, name, color):
        """Draw all the charts for one feature on one dataset."""
        st.markdown(f"##### {name} set ({len(frame):,} rows)")

        if is_continuous(df[feature]):
            # ----- a numeric feature (many different values) -----
            stats = frame.groupby("status")[feature].describe()
            stats.loc["All"] = frame[feature].describe()
            show_table(stats.round(2))

            fig = px.histogram(frame, x=feature, color="status", nbins=40,
                               barmode="overlay", opacity=0.65,
                               color_discrete_map=STATUS_COLORS,
                               title=f"How {feature} is spread out")
            show_chart(fig)

            fig = px.box(frame, x="status", y=feature, color="status",
                         color_discrete_map=STATUS_COLORS,
                         title=f"{feature}: placed vs not placed")
            fig.update_layout(showlegend=False)
            show_chart(fig)

            # Split into 10 equal-sized groups and check the placement rate of each
            groups = pd.qcut(frame[feature], q=10, duplicates="drop")
            table = frame.groupby(groups, observed=True)["placed"].agg(
                rate="mean")
            table["rate"] = table["rate"] * 100
            table.index = [f"{i.left:.1f} to {i.right:.1f}" for i in table.index]
            fig = px.bar(table.reset_index(names="range"), x="range", y="rate",
                         title=f"Placement rate for each 10% slice of {feature}")
            fig.update_traces(marker_color=color)
            fig.update_xaxes(type="category")
            fig.update_yaxes(title="Placement rate (%)")
            show_chart(fig)
        else:
            # ----- a category feature (few different values) -----
            table = placement_rate_by(frame, feature)
            table["share of candidates %"] = (
                table["candidates"] / table["candidates"].sum() * 100)
            show_table(table.rename(columns={"rate": "placement rate %"}).round(1),
                       hide_index=True)

            counts = table.assign(**{feature: table[feature].astype(str)})
            fig = px.bar(counts, x=feature, y="candidates", text="candidates",
                         title=f"Number of candidates by {feature}")
            fig.update_traces(marker_color=color)
            fig.update_xaxes(type="category")
            show_chart(fig)

            show_chart(placement_rate_chart(
                frame, feature, f"Placement rate by {feature}", color))

    if which == "Both side by side":
        left, right = st.columns(2)
        with left:
            draw_feature(train_f, "Training", SPLIT_COLORS["Training"])
        with right:
            draw_feature(test_f, "Testing", SPLIT_COLORS["Testing"])

        st.markdown("##### Do training and testing look alike for this feature?")
        both = pd.concat([train_f.assign(split="Training"),
                          test_f.assign(split="Testing")])
        if is_continuous(df[feature]):
            fig = px.histogram(both, x=feature, color="split", nbins=40,
                               barmode="overlay", opacity=0.6,
                               histnorm="probability density",
                               color_discrete_map=SPLIT_COLORS)
        else:
            share = (both.groupby(["split", feature], observed=True).size()
                     .groupby(level=0).transform(lambda s: s / s.sum() * 100)
                     .rename("share").reset_index())
            share[feature] = share[feature].astype(str)
            fig = px.bar(share, x=feature, y="share", color="split",
                         barmode="group", color_discrete_map=SPLIT_COLORS)
            fig.update_xaxes(type="category")
            fig.update_yaxes(title="Share of the set (%)")
        show_chart(fig)
    elif which == "Training set":
        draw_feature(train_f, "Training", SPLIT_COLORS["Training"])
    else:
        draw_feature(test_f, "Testing", SPLIT_COLORS["Testing"])

# ---------------- Model Performance ----------------
with tab_model:
    st.subheader("How well does the model predict placement?")
    st.caption("The model is trained on the training set only. Sidebar filters "
               "do not apply on this tab.")

    with st.expander("What do these numbers mean?"):
        st.markdown(
            "- **Accuracy**: out of all candidates, how many predictions were right.\n"
            "- **Precision**: when the model says *Placed*, how often is it right.\n"
            "- **Recall**: of the candidates who really were placed, how many "
            "the model found.\n"
            "- **F1**: one number balancing precision and recall.\n"
            "- **ROC-AUC**: how well the model ranks placed above not-placed "
            "candidates (0.5 = guessing, 1.0 = perfect).\n"
            "- If *training* scores are much higher than *testing* scores, the "
            "model has memorised the training data (overfitting).")

    result = train_model(test_size, seed)
    threshold = st.slider("Predict 'Placed' when the probability is at least",
                          0.10, 0.90, 0.50, 0.05)

    scores = pd.DataFrame({
        "Training": score_model(result["train_actual"], result["train_prob"], threshold),
        "Testing": score_model(result["test_actual"], result["test_prob"], threshold)})
    scores["Gap (train - test)"] = scores["Training"] - scores["Testing"]
    show_table(scores.round(3))

    st.markdown("**Confusion matrices** (rows = what really happened, "
                "columns = what the model predicted)")
    left, right = st.columns(2)
    for column, name, actual, prob in [
            (left, "Training", result["train_actual"], result["train_prob"]),
            (right, "Testing", result["test_actual"], result["test_prob"])]:
        with column:
            matrix = confusion_matrix(actual, (prob >= threshold).astype(int))
            fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues",
                            x=["Not Placed", "Placed"], y=["Not Placed", "Placed"],
                            labels=dict(x="Predicted", y="Actual"),
                            title=f"{name} set")
            show_chart(fig)

    fig = go.Figure()
    for name, actual, prob in [("Training", result["train_actual"], result["train_prob"]),
                               ("Testing", result["test_actual"], result["test_prob"])]:
        fpr, tpr, _ = roc_curve(actual, prob)
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines", line=dict(color=SPLIT_COLORS[name]),
            name=f"{name} (AUC {roc_auc_score(actual, prob):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Guessing",
                             line=dict(dash="dash", color="grey")))
    fig.update_layout(title="ROC curve (closer to the top-left is better)",
                      xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    show_chart(fig)

    st.markdown("**Which features matter most?**")
    top_n = st.slider("How many features to show", 5, 25, 10)
    top = result["weights"].head(top_n).iloc[::-1]
    fig = px.bar(top, x="weight", y="feature", orientation="h",
                 title="Green = raises the chance of placement, red = lowers it")
    fig.update_traces(marker_color=np.where(top["weight"] >= 0, "#2E8B57", "#D9534F"))
    show_chart(fig)

# ---------------- Analyst Tasks ----------------
with tab_analyst:
    st.subheader(f"Analyst Tasks ({view})")
    left, right = st.columns(2)
    with left:
        show_chart(placement_rate_chart(current, "experience_category",
                                        "Placement rate by experience"))
        show_chart(placement_rate_chart(current, "company_tier",
                                        "Placement rate by company tier"))
        show_chart(placement_rate_chart(current, "academic_band",
                                        "Placement rate by academic band"))
        show_chart(placement_rate_chart(current, "certifications_count",
                                        "Placement rate by certifications"))
    with right:
        show_chart(average_chart(current, "interview_category", "placement_score",
                                 "Average placement probability by interview category"))
        show_chart(average_chart(current, "skill_match_level", "interview_avg",
                                 "Average interview score by skills match level"))
        show_chart(average_chart(current, "status", "aptitude_score",
                                 "Average aptitude score: Placed vs Not Placed"))
        bands = (current["probability_band"].value_counts().reindex(LEVELS)
                 .rename_axis("band").reset_index(name="candidates"))
        fig = px.bar(bands, x="band", y="candidates", text="candidates",
                     title="Candidates by placement probability band")
        fig.update_traces(marker_color="#3B6FB6", textposition="outside")
        show_chart(fig)

# ---------------- Candidate Results ----------------
with tab_candidates:
    st.subheader("Predicted chance of placement for every candidate")
    st.info("Each candidate has a **placement probability** (0 to 100%). "
            "**High risk** means a low chance of placement (below 30%), "
            "**Medium risk** is 30 to 60%, and **Low risk** is above 60%. "
            "The scores were made with cross-validation, so each one comes from a "
            "model that did not see that candidate. The sidebar filters apply here.")

    # One row per candidate. The data has no candidate ID, so we number the rows.
    people = current.copy()
    people["candidate_id"] = people.index + 1
    people["probability_%"] = people["placement_score"].round(1)
    people["risk_level"] = people["probability_band"].map(RISK_NAMES)

    f1, f2, f3 = st.columns(3)
    chosen_risk = f1.multiselect("Risk level", list(RISK_COLORS), default=list(RISK_COLORS))
    chosen_status = f2.multiselect("Real outcome", ["Placed", "Not Placed"],
                                   default=["Placed", "Not Placed"])
    low_high = f3.slider("Probability range (%)", 0, 100, (0, 100))

    shown = people[people["risk_level"].isin(chosen_risk)
                   & people["status"].isin(chosen_status)
                   & people["probability_%"].between(low_high[0], low_high[1])]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Candidates shown", f"{len(shown):,}")
    k2.metric("Average probability", f"{shown['probability_%'].mean():.1f}%"
              if len(shown) else "-")
    k3.metric("High risk", f"{(shown['risk_level'] == 'High risk').sum():,}")
    k4.metric("Low risk", f"{(shown['risk_level'] == 'Low risk').sum():,}")

    if shown.empty:
        st.warning("No candidates match these choices.")
    else:
        counts = shown["risk_level"].value_counts().reindex(list(RISK_COLORS)).dropna()
        fig = px.pie(names=counts.index, values=counts.values, hole=0.5,
                     color=counts.index, color_discrete_map=RISK_COLORS,
                     title="Candidates by risk level")
        show_chart(fig)

        columns = ["candidate_id", "status", "probability_%", "risk_level",
                   "experience_category", "years_of_experience", "technical_score",
                   "skills_match_percentage", "expected_ctc_lpa", "job_role_match",
                   "layoff_history"]
        table = shown[columns].sort_values("probability_%")
        show_table(table.head(1000), hide_index=True)
        st.caption(f"{len(table):,} candidates (first 1,000 shown, lowest chance first). "
                   "Click a column title to sort.")
        st.download_button("Download these results as CSV",
                           table.to_csv(index=False).encode("utf-8"),
                           file_name="candidate_results.csv", mime="text/csv")

    # ----- one candidate in detail -----
    st.markdown("---")
    st.subheader("Look at one candidate")
    candidate_id = int(st.number_input("Candidate ID (1 to %d)" % len(df),
                                       min_value=1, max_value=len(df), value=1))
    person = df.loc[candidate_id - 1]
    chance = float(person["placement_score"])

    d1, d2, d3 = st.columns(3)
    d1.metric("Placement probability", f"{chance:.1f}%")
    d2.metric("Risk level", RISK_NAMES[person["probability_band"]])
    d3.metric("Real outcome", person["status"])
    st.progress(min(max(chance / 100, 0.0), 1.0))

    profile = pd.DataFrame({
        "Detail": ["Experience", "Technical score", "Aptitude score",
                   "Communication score", "Skills match %", "Expected CTC (LPA)",
                   "Company tier", "Job role match", "Layoff history"],
        "Value": [f"{person['years_of_experience']} years ({person['experience_category']})",
                  round(person["technical_score"], 1), round(person["aptitude_score"], 1),
                  round(person["communication_score"], 1),
                  round(person["skills_match_percentage"], 1),
                  round(person["expected_ctc_lpa"], 1), person["company_tier"],
                  person["job_role_match"], person["layoff_history"]]})
    p1, p2 = st.columns([1, 2])
    with p1:
        show_table(profile.astype(str), hide_index=True)
    with p2:
        show_explanation(train_model(test_size, seed),
                         df.loc[[candidate_id - 1], MODEL_COLUMNS])
    st.caption("The probability is the saved cross-validated score. The chart uses "
               "the model's weights to show which details helped or hurt this candidate.")

# ---------------- Predict New Data ----------------
with tab_predict:
    st.subheader("Predict placement for new candidates")
    st.info("Use this tab for **future candidates**. Upload a CSV file with one row "
            "per candidate, or fill in one candidate by hand. The model gives each "
            "candidate a placement probability and a risk level. "
            "Predictions are estimates to support recruiters, not final decisions.")

    result = train_model(test_size, seed)
    mode = st.radio("How do you want to enter candidates?",
                    ["Upload a CSV file", "Fill in one candidate"], horizontal=True)

    if mode == "Upload a CSV file":
        st.markdown("**Step 1: get the template.** It shows the columns your file needs.")
        template = df[MODEL_COLUMNS].head(5)
        st.download_button("Download CSV template (5 example rows)",
                           template.to_csv(index=False).encode("utf-8"),
                           file_name="candidate_template.csv", mime="text/csv")

        with st.expander("Which values are allowed in each column?"):
            rules = []
            for column in MODEL_COLUMNS:
                if column in RANKED_COLUMNS + TEXT_COLUMNS:
                    allowed = ", ".join(sorted(df[column].dropna().unique()))
                else:
                    allowed = f"a number from {df[column].min():.1f} to {df[column].max():.1f}"
                rules.append({"column": column, "allowed values": allowed})
            show_table(pd.DataFrame(rules), hide_index=True)
            st.caption("Extra columns in your file are ignored. Numbers outside these "
                       "ranges still get a prediction, but it is less reliable because "
                       "the model never saw such values.")

        st.markdown("**Step 2: upload your file.**")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

        if uploaded is not None:
            raw = None
            try:
                raw = pd.read_csv(uploaded)
            except Exception as problem:
                st.error(f"The file could not be read as a CSV: {problem}")

            if raw is not None:
                st.write(f"Read **{len(raw):,}** rows and **{raw.shape[1]}** columns.")
                data, errors, warnings = clean_new_data(raw)

                for message in errors:
                    st.error(message)
                for message in warnings:
                    st.warning(message)

            if raw is not None and not errors:
                predictions = predict_table(result, data, raw)
                st.success("Predictions are ready.")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Candidates", f"{len(predictions):,}")
                m2.metric("Average probability",
                          f"{predictions['placement_probability_%'].mean():.1f}%")
                m3.metric("High risk",
                          f"{(predictions['risk_level'] == 'High risk').sum():,}")
                m4.metric("Likely placed",
                          f"{(predictions['prediction'] == 'Likely placed').sum():,}")

                fig = px.histogram(predictions, x="placement_probability_%", nbins=20,
                                   color="risk_level", color_discrete_map=RISK_COLORS,
                                   title="Placement probability of the uploaded candidates")
                fig.update_xaxes(title="Placement probability (%)")
                show_chart(fig)

                show_table(predictions.head(1000), hide_index=True)
                st.download_button("Download predictions as CSV",
                                   predictions.to_csv(index=False).encode("utf-8"),
                                   file_name="predictions.csv", mime="text/csv")

                with st.expander("Why did one candidate get this score?"):
                    number = int(st.number_input("Candidate number", 1, len(predictions), 1))
                    show_explanation(result, data.iloc[[number - 1]])

    else:
        st.markdown("Fill in the details and press **Predict**. The first option in "
                    "each box is the most common value in the training data.")
        with st.form("one_candidate"):
            entered = {}

            st.markdown("##### Marks, scores and salary")
            cols = st.columns(3)
            for i, name in enumerate(NUMBER_COLUMNS):
                low, high = float(df[name].min()), float(df[name].max())
                middle = float(np.clip(df[name].median(), low, high))
                entered[name] = cols[i % 3].number_input(
                    name, min_value=low, max_value=high, value=round(middle, 1), step=0.5)

            st.markdown("##### Counts and durations")
            cols = st.columns(4)
            for i, name in enumerate(COUNT_COLUMNS):
                options = sorted(int(v) for v in df[name].dropna().unique())
                middle = df[name].median()
                start = min(range(len(options)), key=lambda k: abs(options[k] - middle))
                entered[name] = cols[i % 4].selectbox(name, options, index=start)

            st.markdown("##### Job and personal details")
            cols = st.columns(3)
            for i, name in enumerate(RANKED_COLUMNS + TEXT_COLUMNS):
                options = RANKED_VALUES.get(name) or sorted(df[name].dropna().unique())
                common = df[name].mode()[0]
                entered[name] = cols[i % 3].selectbox(
                    name, options, index=options.index(common))

            submitted = st.form_submit_button("Predict")

        if submitted:
            one = pd.DataFrame([entered])[MODEL_COLUMNS]
            chance = float(result["model"].predict_proba(one)[0, 1])

            r1, r2, r3 = st.columns(3)
            r1.metric("Placement probability", f"{chance * 100:.1f}%")
            r2.metric("Risk level", risk_level(np.array([chance]))[0])
            r3.metric("Prediction", decision_text(chance).item())
            st.progress(min(max(chance, 0.0), 1.0))

            if entered["technical_score"] < 60 or entered["skills_match_percentage"] < 55:
                st.warning("In the training data, no candidate with a technical score "
                           "below 60 or a skills match below 55% was placed.")
            show_explanation(result, one)

# ---------------- Data ----------------
with tab_data:
    st.subheader("Browse and download the data")
    choice = st.radio("Which data?", ["Training set", "Testing set", "Filtered view"],
                      horizontal=True)
    chosen = {"Training set": train_f, "Testing set": test_f,
              "Filtered view": current}[choice]
    show_table(chosen.head(1000))
    st.caption(f"{len(chosen):,} rows in total (first 1,000 shown)")
    st.download_button(f"Download {choice.lower()} as CSV",
                       chosen.to_csv(index=False).encode("utf-8"),
                       file_name=choice.lower().replace(" ", "_") + ".csv",
                       mime="text/csv")
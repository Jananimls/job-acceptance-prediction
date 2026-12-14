"""
JOB ACCEPTANCE PREDICTION DASHBOARD

"""

# ----------------------------------------------------------------------
# STEP 1: Imports and settings
# ----------------------------------------------------------------------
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

# The columns the model is allowed to learn from.
NUMBER_COLUMNS = ["ssc_percentage", "hsc_percentage", "degree_percentage",
                  "technical_score", "aptitude_score", "communication_score",
                  "skills_match_percentage", "previous_ctc_lpa",
                  "expected_ctc_lpa"]
COUNT_COLUMNS = ["age_years", "certifications_count", "notice_period_days",
                 "years_of_experience", "employment_gap_months"]
RANKED_COLUMNS = ["company_tier", "competition_level"]   # have a natural order
TEXT_COLUMNS = ["gender", "degree_specialization", "internship_experience",
                "career_switch_willingness", "relevant_experience",
                "job_role_match", "bond_requirement", "layoff_history",
                "relocation_willingness"]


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
    return pd.read_csv("cleaned_job_placement.csv")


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
@st.cache_data
def train_model(test_size, seed):
    train_rows, test_rows = get_split_rows(test_size, seed)

    # Inputs (X) and the answer we want to predict (y: 1 = placed, 0 = not)
    X = df[NUMBER_COLUMNS + COUNT_COLUMNS + RANKED_COLUMNS + TEXT_COLUMNS]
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
            ("encode", OrdinalEncoder(categories=[["Tier 3", "Tier 2", "Tier 1"],
                                                  LEVELS])),
            ("scale", MinMaxScaler())]), RANKED_COLUMNS),
        # other text: one yes/no column per option ("one-hot")
        ("text", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))]), TEXT_COLUMNS),
    ])
    model = Pipeline([("prepare", prepare),
                      ("model", LogisticRegression(max_iter=5000))])

    # LEARN from the training rows only
    model.fit(X.loc[train_rows], y.loc[train_rows])

    # Which features matter most? (bigger absolute weight = stronger effect)
    weights = pd.DataFrame({
        "feature": model.named_steps["prepare"].get_feature_names_out(),
        "weight": model.named_steps["model"].coef_[0]})
    weights = weights.sort_values("weight", key=abs, ascending=False)

    # Predicted probability of "placed" for every row in each set
    return {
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
tab_overview, tab_split, tab_feature, tab_model, tab_analyst, tab_data = st.tabs(
    ["Overview", "Train vs Test", "Feature Explorer", "Model Performance",
     "Analyst Tasks", "Data"])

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

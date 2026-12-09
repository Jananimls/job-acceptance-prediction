import pandas as pd
import streamlit as st

st.set_page_config(page_title="Job Acceptance Dashboard", layout="wide")
st.title("Job Acceptance Prediction Dashboard")

# ---------- Load data ----------
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_job_placement.csv")

df = load_data()
order = ["Low", "Medium", "High"]

# ---------- KPIs ----------
total = len(df)
placement_rate = df["placed"].mean() * 100
acceptance_rate = placement_rate                  # Placed = Job Accepted
dropout_rate = 100 - acceptance_rate              # Not Placed = Job Rejected
avg_interview = df["interview_avg"].mean()
avg_skills = df["skills_match_percentage"].mean()
high_risk = (df["probability_band"] == "Low").mean() * 100   # Low placement probability

st.subheader("Key KPIs")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Candidates", f"{total:,}")
c2.metric("Placement Rate", f"{placement_rate:.1f}%")
c3.metric("Job Acceptance Rate", f"{acceptance_rate:.1f}%")
c4.metric("Offer Dropout Rate", f"{dropout_rate:.1f}%")

c5, c6, c7 = st.columns(3)
c5.metric("Average Interview Score", f"{avg_interview:.1f}")
c6.metric("Average Skills Match %", f"{avg_skills:.1f}%")
c7.metric("High-Risk Candidate %", f"{high_risk:.1f}%")

st.divider()

# ---------- Analyst task charts ----------
st.subheader("Analyst Tasks")

left, right = st.columns(2)

with left:
    st.markdown("**Placement rate by experience**")
    exp = (df.groupby("experience_category")["placed"].mean() * 100).reindex(["Fresher", "Junior", "Senior"])
    st.bar_chart(exp)

    st.markdown("**Placement rate by company tier**")
    tier = df.groupby("company_tier")["placed"].mean() * 100
    st.bar_chart(tier)

    st.markdown("**Placement rate by academic band**")
    acad = (df.groupby("academic_band")["placed"].mean() * 100).reindex(order)
    st.bar_chart(acad)

    st.markdown("**Placement rate by certifications**")
    cert = df.groupby("certifications_count")["placed"].mean() * 100
    st.bar_chart(cert)

with right:
    st.markdown("**Average placement probability by interview category**")
    inter = df.groupby("interview_category")["placement_score"].mean().reindex(order)
    st.bar_chart(inter)

    st.markdown("**Average interview score by skills match level**")
    skill = df.groupby("skill_match_level")["interview_avg"].mean().reindex(order)
    st.bar_chart(skill)

    st.markdown("**Average aptitude score: Placed vs Not Placed**")
    apt = df.groupby("status")["aptitude_score"].mean()
    st.bar_chart(apt)

    st.markdown("**Candidates by placement probability band**")
    band = df["probability_band"].value_counts().reindex(order)
    st.bar_chart(band)

"""Interactive Data Science & Tech Salary Analytics Dashboard built with Streamlit."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    rating_vs_salary_scatter,
    role_summary_bar,
    salary_by_company_size,
    salary_by_role_box,
    salary_distribution_histogram,
    skill_demand_and_premium_chart,
    skill_role_heatmap,
    top_sectors_bar,
    top_states_bar,
    us_state_choropleth,
)
from src.data_loader import (
    DEFAULT_DATA_PATH,
    SKILL_COLUMNS,
    compute_skill_summary,
    load_and_clean_data,
)

st.set_page_config(
    page_title="Salary Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(30, 41, 59, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading salary dataset...")
def get_dataset(uploaded_bytes: bytes | None = None) -> pd.DataFrame:
    """Load the default dataset or an uploaded CSV buffer."""
    if uploaded_bytes is not None:
        from io import BytesIO

        return load_and_clean_data(BytesIO(uploaded_bytes))
    return load_and_clean_data(DEFAULT_DATA_PATH)


def render_sidebar(df: pd.DataFrame) -> tuple[pd.DataFrame, bytes | None]:
    """Render sidebar controls and return the filtered DataFrame."""
    st.sidebar.header("Dataset & Filters")

    uploaded = st.sidebar.file_uploader(
        "Upload compatible CSV (optional)",
        type=["csv"],
        help="Defaults to the bundled Glassdoor Data Science dataset (eda_data.csv).",
    )
    uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
    if uploaded_bytes is not None:
        df = get_dataset(uploaded_bytes)

    include_hourly = st.sidebar.toggle(
        "Include hourly roles (annualized ×2,000 hrs)",
        value=True,
        help="24 postings in the default dataset report hourly rates; when enabled they are annualized to $K/yr.",
    )

    working = df.copy()
    if not include_hourly and "hourly" in working.columns:
        working = working[working["hourly"] != 1]

    if working.empty:
        return working, uploaded_bytes

    # Role filter
    roles = sorted(working["role_category"].dropna().unique())
    selected_roles = st.sidebar.multiselect("Role Category", options=roles, default=roles)

    # Seniority filter
    seniorities = sorted(working["seniority_label"].dropna().unique())
    selected_seniorities = st.sidebar.multiselect(
        "Seniority Level", options=seniorities, default=seniorities
    )

    # State filter
    states = sorted(working["job_state"].dropna().unique())
    selected_states = st.sidebar.multiselect(
        "State", options=states, default=[], placeholder="All states"
    )

    # Sector filter
    sectors = sorted(working["Sector"].dropna().unique())
    selected_sectors = st.sidebar.multiselect(
        "Sector", options=sectors, default=[], placeholder="All sectors"
    )

    # Company Size filter
    sizes = sorted(working["Size"].dropna().unique())
    selected_sizes = st.sidebar.multiselect(
        "Company Size", options=sizes, default=[], placeholder="All company sizes"
    )

    # Salary range slider
    valid_sal = working["annual_avg_salary"].dropna()
    if valid_sal.empty:
        return working.iloc[0:0].copy(), uploaded_bytes

    min_sal = int(valid_sal.min())
    max_sal = int(valid_sal.max()) + 1
    if min_sal == max_sal:
        max_sal = min_sal + 1
    salary_range = st.sidebar.slider(
        "Annual Salary Range ($K)",
        min_value=min_sal,
        max_value=max_sal,
        value=(min_sal, max_sal),
    )

    # Rating slider
    min_rating = st.sidebar.slider(
        "Minimum Glassdoor Rating",
        min_value=1.0,
        max_value=5.0,
        value=1.0,
        step=0.1,
    )

    # Required skills filter
    available_skills = {col: label for col, label in SKILL_COLUMNS.items() if col in working.columns}
    selected_skill_labels = st.sidebar.multiselect(
        "Must Require Skills",
        options=list(available_skills.values()),
        default=[],
        placeholder="Any skills",
    )

    # Apply filters
    mask = (
        working["role_category"].isin(selected_roles)
        & working["seniority_label"].isin(selected_seniorities)
        & working["annual_avg_salary"].between(salary_range[0], salary_range[1])
    )
    if selected_states:
        mask &= working["job_state"].isin(selected_states)
    if selected_sectors:
        mask &= working["Sector"].isin(selected_sectors)
    if selected_sizes:
        mask &= working["Size"].isin(selected_sizes)
    if min_rating > 1.0 and "Rating" in working.columns:
        mask &= working["Rating"].fillna(0) >= min_rating

    label_to_col = {v: k for k, v in available_skills.items()}
    for skill_label in selected_skill_labels:
        mask &= working[label_to_col[skill_label]] == 1

    return working[mask].copy(), uploaded_bytes


def render_kpis(filtered: pd.DataFrame, baseline: pd.DataFrame) -> None:
    """Render top KPI summary cards comparing filtered slice to overall baseline."""
    total_base = len(baseline)
    total_curr = len(filtered)
    pct_of_total = (total_curr / total_base * 100) if total_base else 0.0

    med_sal = filtered["annual_avg_salary"].median()
    base_med_sal = baseline["annual_avg_salary"].median()
    med_delta = med_sal - base_med_sal

    mean_sal = filtered["annual_avg_salary"].mean()
    p25 = filtered["annual_avg_salary"].quantile(0.25)
    p75 = filtered["annual_avg_salary"].quantile(0.75)

    avg_rating = filtered["Rating"].mean()
    base_rating = baseline["Rating"].mean()
    rating_delta = avg_rating - base_rating

    python_share = filtered["python_yn"].mean() * 100 if "python_yn" in filtered.columns else 0.0
    unique_companies = filtered["company_txt"].nunique()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Matching Postings",
        f"{total_curr:,}",
        f"{pct_of_total:.1f}% of {total_base:,} total",
    )
    c2.metric(
        "Median Annual Salary",
        f"${med_sal:,.1f}K",
        f"{med_delta:+.1f}K vs overall",
    )
    c3.metric(
        "Mean Salary (IQR)",
        f"${mean_sal:,.1f}K",
        f"P25 ${p25:.0f}K – P75 ${p75:.0f}K",
        delta_color="off",
    )
    c4.metric(
        "Avg Company Rating",
        f"{avg_rating:.2f} ★" if pd.notna(avg_rating) else "N/A",
        f"{rating_delta:+.2f} vs overall" if pd.notna(rating_delta) else None,
    )
    c5.metric(
        "Python Demand",
        f"{python_share:.1f}%",
        f"{unique_companies:,} unique companies",
        delta_color="off",
    )


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    st.title("📊 Data Science Salary & Job Market Analytics")
    st.caption(
        "Explore compensation benchmarks, geographic hiring hubs, in-demand technical skills, "
        "and company insights from Glassdoor job postings."
    )

    raw_df = get_dataset()
    filtered_df, uploaded_bytes = render_sidebar(raw_df)
    baseline_df = get_dataset(uploaded_bytes) if uploaded_bytes is not None else raw_df

    if filtered_df.empty:
        st.warning("No job postings match your current filter selection. Try broadening the sidebar filters.")
        return

    render_kpis(filtered_df, baseline_df)
    st.divider()

    tab_overview, tab_geo, tab_skills, tab_company, tab_explorer = st.tabs(
        [
            "💰 Compensation Overview",
            "🗺️ Geographic Insights",
            "🛠️ Skills & Tech Stack",
            "🏢 Companies & Industries",
            "🔎 Data Explorer",
        ]
    )

    # 1. Compensation Overview
    with tab_overview:
        col_left, col_right = st.columns([1.25, 1])
        with col_left:
            st.plotly_chart(salary_distribution_histogram(filtered_df), use_container_width=True)
        with col_right:
            st.plotly_chart(role_summary_bar(filtered_df), use_container_width=True)

        st.plotly_chart(salary_by_role_box(filtered_df), use_container_width=True)

        role_table = (
            filtered_df.groupby(["role_category", "seniority_label"], as_index=False)
            .agg(
                Postings=("annual_avg_salary", "count"),
                Min_K=("annual_min_salary", "mean"),
                Median_K=("annual_avg_salary", "median"),
                Mean_K=("annual_avg_salary", "mean"),
                Max_K=("annual_max_salary", "mean"),
                Avg_Spread_K=("salary_spread", "mean"),
            )
            .sort_values(["Postings", "Median_K"], ascending=[False, False])
        )
        role_table.columns = [
            "Role Category",
            "Seniority",
            "Postings",
            "Avg Min ($K)",
            "Median ($K)",
            "Mean ($K)",
            "Avg Max ($K)",
            "Avg Band Width ($K)",
        ]
        st.subheader("Compensation Breakdown by Role & Seniority")
        st.dataframe(
            role_table,
            column_config={
                "Avg Min ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                "Median ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                "Mean ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                "Avg Max ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                "Avg Band Width ($K)": st.column_config.NumberColumn(format="$%.1fK"),
            },
            use_container_width=True,
            hide_index=True,
        )

    # 2. Geographic Insights
    with tab_geo:
        map_metric = st.radio(
            "Map Metric",
            options=["mean_salary", "median_salary", "job_count"],
            format_func=lambda m: {
                "mean_salary": "Mean Annual Salary ($K)",
                "median_salary": "Median Annual Salary ($K)",
                "job_count": "Job Posting Count",
            }[m],
            horizontal=True,
        )
        col_map, col_states = st.columns([1.35, 1])
        with col_map:
            st.plotly_chart(us_state_choropleth(filtered_df, metric=map_metric), use_container_width=True)
        with col_states:
            st.plotly_chart(top_states_bar(filtered_df), use_container_width=True)

        state_summary = (
            filtered_df[filtered_df["job_state"] != "UNKNOWN"]
            .groupby("job_state", as_index=False)
            .agg(
                Postings=("annual_avg_salary", "count"),
                Median_K=("annual_avg_salary", "median"),
                Mean_K=("annual_avg_salary", "mean"),
                Avg_Rating=("Rating", "mean"),
                Companies=("company_txt", "nunique"),
            )
            .sort_values("Postings", ascending=False)
        )
        state_summary.columns = [
            "State",
            "Postings",
            "Median Salary ($K)",
            "Mean Salary ($K)",
            "Avg Rating",
            "Unique Companies",
        ]
        st.subheader("State-by-State Market Summary")
        st.dataframe(
            state_summary,
            column_config={
                "Median Salary ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                "Mean Salary ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                "Avg Rating": st.column_config.NumberColumn(format="%.2f ★"),
            },
            use_container_width=True,
            hide_index=True,
        )

    # 3. Skills & Tech Stack
    with tab_skills:
        skill_df = compute_skill_summary(filtered_df)
        if skill_df.empty:
            st.info("No skill indicator columns were found in this dataset.")
        else:
            col_sk1, col_sk2 = st.columns([1.15, 1])
            with col_sk1:
                st.plotly_chart(skill_demand_and_premium_chart(skill_df), use_container_width=True)
            with col_sk2:
                st.plotly_chart(skill_role_heatmap(filtered_df), use_container_width=True)

            st.subheader("Skill Demand & Salary Premium Table")
            display_skill = skill_df.drop(columns=["skill_col"])
            st.dataframe(
                display_skill,
                column_config={
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Avg Salary With ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                    "Avg Salary Without ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                    "Salary Premium ($K)": st.column_config.NumberColumn(format="%+.1fK"),
                },
                use_container_width=True,
                hide_index=True,
            )

    # 4. Companies & Industries
    with tab_company:
        col_sec, col_scat = st.columns(2)
        with col_sec:
            st.plotly_chart(top_sectors_bar(filtered_df), use_container_width=True)
        with col_scat:
            st.plotly_chart(rating_vs_salary_scatter(filtered_df), use_container_width=True)

        col_size, col_top_co = st.columns([1.1, 1])
        with col_size:
            st.plotly_chart(salary_by_company_size(filtered_df), use_container_width=True)
        with col_top_co:
            st.subheader("Top Hiring Companies")
            top_companies = (
                filtered_df.groupby("company_txt", as_index=False)
                .agg(
                    Postings=("annual_avg_salary", "count"),
                    Mean_Salary=("annual_avg_salary", "mean"),
                    Rating=("Rating", "mean"),
                    Sector=("Sector", "first"),
                )
                .sort_values(["Postings", "Mean_Salary"], ascending=[False, False])
                .head(15)
            )
            top_companies.columns = ["Company", "Postings", "Mean Salary ($K)", "Rating", "Sector"]
            st.dataframe(
                top_companies,
                column_config={
                    "Mean Salary ($K)": st.column_config.NumberColumn(format="$%.1fK"),
                    "Rating": st.column_config.NumberColumn(format="%.1f ★"),
                },
                use_container_width=True,
                hide_index=True,
            )

    # 5. Data Explorer
    with tab_explorer:
        search_col, download_col = st.columns([3, 1])
        with search_col:
            query = st.text_input(
                "Search job titles, companies, locations, or descriptions",
                placeholder="e.g., NLP, remote, healthcare, machine learning...",
            )

        explorer_df = filtered_df.copy()
        if query.strip():
            q = query.strip().lower()
            text_cols = [c for c in ["Job Title", "company_txt", "Location", "Job Description"] if c in explorer_df.columns]
            match_mask = pd.Series(False, index=explorer_df.index)
            for col in text_cols:
                match_mask |= explorer_df[col].fillna("").astype(str).str.lower().str.contains(q, regex=False)
            explorer_df = explorer_df[match_mask]

        with download_col:
            st.write("")
            st.write("")
            csv_bytes = explorer_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Filtered CSV",
                data=csv_bytes,
                file_name="filtered_salary_data.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.caption(f"Showing {len(explorer_df):,} matching job postings.")

        display_cols = [
            col
            for col in [
                "Job Title",
                "company_txt",
                "role_category",
                "seniority_label",
                "Location",
                "Sector",
                "Rating",
                "annual_min_salary",
                "annual_avg_salary",
                "annual_max_salary",
                "pay_type",
            ]
            if col in explorer_df.columns
        ]
        st.dataframe(
            explorer_df[display_cols].rename(
                columns={
                    "company_txt": "Company",
                    "role_category": "Role",
                    "seniority_label": "Seniority",
                    "annual_min_salary": "Min ($K)",
                    "annual_avg_salary": "Avg ($K)",
                    "annual_max_salary": "Max ($K)",
                    "pay_type": "Pay Type",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        if not explorer_df.empty and "Job Description" in explorer_df.columns:
            with st.expander("Inspect Individual Job Description"):
                options = explorer_df.index.tolist()
                selected_idx = st.selectbox(
                    "Select a posting",
                    options=options,
                    format_func=lambda idx: (
                        f"{explorer_df.loc[idx, 'Job Title']} — "
                        f"{explorer_df.loc[idx, 'company_txt']} "
                        f"(${explorer_df.loc[idx, 'annual_avg_salary']:.1f}K)"
                    ),
                )
                row = explorer_df.loc[selected_idx]
                st.markdown(
                    f"**{row.get('Job Title', '')}** at **{row.get('company_txt', '')}** "
                    f"| {row.get('Location', '')} | Estimate: `{row.get('Salary Estimate', '')}`"
                )
                st.text(str(row.get("Job Description", "")))


if __name__ == "__main__":
    main()

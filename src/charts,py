"""Plotly chart builders for the Data Science Salary Analytics Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import COMPANY_SIZE_ORDER, SKILL_COLUMNS

PALETTE = [
    "#3B82F6",
    "#10B981",
    "#F59E0B",
    "#8B5CF6",
    "#EC4899",
    "#06B6D4",
    "#EF4444",
]


def _style_fig(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply consistent layout styling across all dashboard figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=16, r=16, t=44, b=16),
        font=dict(family="sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _empty_fig(title: str, height: int = 400) -> go.Figure:
    """Return a clean placeholder figure when no data matches."""
    fig = go.Figure()
    fig.add_annotation(
        text="No data available for current filters",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#94A3B8"),
    )
    fig.update_layout(title=title, xaxis=dict(visible=False), yaxis=dict(visible=False))
    return _style_fig(fig, height=height)


def salary_distribution_histogram(df: pd.DataFrame) -> go.Figure:
    """Build an interactive salary histogram with marginal box plot."""
    if df["annual_avg_salary"].dropna().empty:
        return _empty_fig("Annual Salary Distribution by Role Category", height=430)
    median_val = df["annual_avg_salary"].median()
    fig = px.histogram(
        df,
        x="annual_avg_salary",
        color="role_category",
        nbins=30,
        marginal="box",
        color_discrete_sequence=PALETTE,
        labels={
            "annual_avg_salary": "Annual Salary ($K)",
            "role_category": "Role Category",
        },
        title="Annual Salary Distribution by Role Category",
    )
    if pd.notna(median_val):
        fig.add_vline(
            x=median_val,
            line_dash="dash",
            line_color="#F8FAFC",
            annotation_text=f"Median: ${median_val:.1f}K",
            annotation_position="top right",
        )
    fig.update_layout(barmode="overlay")
    fig.update_traces(opacity=0.78)
    return _style_fig(fig, height=430)


def salary_by_role_box(df: pd.DataFrame) -> go.Figure:
    """Box plot comparing salary spread across role categories and seniority."""
    order = (
        df.groupby("role_category")["annual_avg_salary"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig = px.box(
        df,
        x="role_category",
        y="annual_avg_salary",
        color="seniority_label",
        category_orders={"role_category": order},
        color_discrete_sequence=["#3B82F6", "#10B981", "#64748B"],
        labels={
            "role_category": "Role Category",
            "annual_avg_salary": "Annual Salary ($K)",
            "seniority_label": "Seniority",
        },
        title="Salary Range by Role Category & Seniority",
    )
    return _style_fig(fig, height=430)


def role_summary_bar(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of mean salary and posting count by role."""
    agg = (
        df.groupby("role_category", as_index=False)
        .agg(
            mean_salary=("annual_avg_salary", "mean"),
            median_salary=("annual_avg_salary", "median"),
            job_count=("annual_avg_salary", "count"),
        )
        .sort_values("mean_salary", ascending=True)
    )
    if agg.empty:
        return _empty_fig("Mean Salary & Volume by Role Category", height=380)
    agg["label"] = agg.apply(lambda r: f"${r['mean_salary']:.1f}K ({int(r['job_count'])} jobs)", axis=1)
    fig = px.bar(
        agg,
        x="mean_salary",
        y="role_category",
        orientation="h",
        text="label",
        color="mean_salary",
        color_continuous_scale="Blues",
        labels={"mean_salary": "Mean Annual Salary ($K)", "role_category": "Role Category"},
        title="Mean Salary & Volume by Role Category",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_coloraxes(showscale=False)
    return _style_fig(fig, height=380)


def us_state_choropleth(df: pd.DataFrame, metric: str = "mean_salary") -> go.Figure:
    """US state choropleth showing compensation or job volume by state."""
    state_agg = (
        df[df["job_state"].str.len() == 2]
        .groupby("job_state", as_index=False)
        .agg(
            mean_salary=("annual_avg_salary", "mean"),
            median_salary=("annual_avg_salary", "median"),
            job_count=("annual_avg_salary", "count"),
        )
    )
    if state_agg.empty:
        return _empty_fig("US Market Map", height=460)
    metric_labels = {
        "mean_salary": "Mean Salary ($K)",
        "median_salary": "Median Salary ($K)",
        "job_count": "Job Postings",
    }
    fig = px.choropleth(
        state_agg,
        locations="job_state",
        locationmode="USA-states",
        color=metric,
        scope="usa",
        color_continuous_scale="Tealgrn" if metric == "job_count" else "Blues",
        hover_name="job_state",
        hover_data={
            "mean_salary": ":.1f",
            "median_salary": ":.1f",
            "job_count": True,
            "job_state": False,
        },
        labels=metric_labels,
        title=f"US Market Map — {metric_labels[metric]} by State",
    )
    fig.update_geos(bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)")
    return _style_fig(fig, height=460)


def top_states_bar(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Bar chart of top hiring states with mean salary overlay."""
    state_agg = (
        df[df["job_state"] != "UNKNOWN"]
        .groupby("job_state", as_index=False)
        .agg(
            job_count=("annual_avg_salary", "count"),
            mean_salary=("annual_avg_salary", "mean"),
        )
        .sort_values("job_count", ascending=False)
        .head(top_n)
        .sort_values("job_count", ascending=True)
    )
    if state_agg.empty:
        return _empty_fig("Top States by Job Volume", height=430)
    state_agg["label"] = state_agg.apply(
        lambda r: f"{int(r['job_count'])} | ${r['mean_salary']:.0f}K", axis=1
    )
    fig = px.bar(
        state_agg,
        x="job_count",
        y="job_state",
        orientation="h",
        color="mean_salary",
        color_continuous_scale="Viridis",
        text="label",
        labels={
            "job_count": "Job Postings",
            "job_state": "State",
            "mean_salary": "Mean Salary ($K)",
        },
        title=f"Top {min(top_n, len(state_agg))} States by Job Volume",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    return _style_fig(fig, height=430)


def skill_demand_and_premium_chart(skill_df: pd.DataFrame) -> go.Figure:
    """Grouped bar comparing mean salary with vs without each skill."""
    melted = skill_df.melt(
        id_vars=["Skill", "Job Count", "Share (%)", "Salary Premium ($K)"],
        value_vars=["Avg Salary With ($K)", "Avg Salary Without ($K)"],
        var_name="Condition",
        value_name="Mean Salary ($K)",
    )
    fig = px.bar(
        melted,
        x="Skill",
        y="Mean Salary ($K)",
        color="Condition",
        barmode="group",
        text_auto=".1f",
        color_discrete_map={
            "Avg Salary With ($K)": "#10B981",
            "Avg Salary Without ($K)": "#475569",
        },
        title="Compensation Impact: Mean Salary With vs Without Skill",
    )
    fig.update_traces(textposition="outside")
    return _style_fig(fig, height=400)


def skill_role_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap showing % of postings requiring each skill per role category."""
    available_skills = [c for c in SKILL_COLUMNS if c in df.columns]
    if not available_skills or df.empty:
        return _style_fig(go.Figure(), height=360)

    pivot = df.groupby("role_category")[available_skills].mean() * 100
    pivot = pivot.rename(columns=SKILL_COLUMNS).round(1)

    fig = px.imshow(
        pivot,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Blues",
        labels=dict(x="Skill", y="Role Category", color="Share (%)"),
        title="Skill Demand (%) Across Role Categories",
    )
    return _style_fig(fig, height=400)


def top_sectors_bar(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Horizontal bar of top sectors by job volume and mean salary."""
    sec_agg = (
        df[df["Sector"] != "Unknown"]
        .groupby("Sector", as_index=False)
        .agg(
            job_count=("annual_avg_salary", "count"),
            mean_salary=("annual_avg_salary", "mean"),
        )
        .sort_values("job_count", ascending=False)
        .head(top_n)
        .sort_values("mean_salary", ascending=True)
    )
    if sec_agg.empty:
        return _empty_fig("Top Sectors: Salary vs Posting Volume", height=430)
    sec_agg["label"] = sec_agg.apply(
        lambda r: f"${r['mean_salary']:.1f}K ({int(r['job_count'])})", axis=1
    )
    fig = px.bar(
        sec_agg,
        x="mean_salary",
        y="Sector",
        orientation="h",
        color="job_count",
        color_continuous_scale="Teal",
        text="label",
        labels={
            "mean_salary": "Mean Annual Salary ($K)",
            "Sector": "Sector",
            "job_count": "Postings",
        },
        title=f"Top {min(top_n, len(sec_agg))} Sectors: Salary vs Posting Volume",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    return _style_fig(fig, height=430)


def rating_vs_salary_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot comparing company Glassdoor rating against offered salary."""
    plot_df = df.dropna(subset=["Rating", "annual_avg_salary"]).copy()
    if plot_df.empty:
        return _empty_fig("Company Rating vs Annual Salary", height=430)
    fig = px.scatter(
        plot_df,
        x="Rating",
        y="annual_avg_salary",
        color="role_category",
        hover_name="company_txt",
        hover_data={
            "Job Title": True,
            "Location": True,
            "annual_avg_salary": ":.1f",
            "Rating": ":.1f",
            "role_category": False,
        },
        color_discrete_sequence=PALETTE,
        opacity=0.78,
        labels={
            "Rating": "Glassdoor Company Rating (★)",
            "annual_avg_salary": "Annual Salary ($K)",
            "role_category": "Role Category",
        },
        title="Company Rating vs Annual Salary",
    )
    return _style_fig(fig, height=430)


def salary_by_company_size(df: pd.DataFrame) -> go.Figure:
    """Box/violin or bar chart showing salary distribution across company sizes."""
    present_sizes = [s for s in COMPANY_SIZE_ORDER if s in set(df["Size"])]
    extra_sizes = [s for s in sorted(df["Size"].unique()) if s not in present_sizes]
    ordered = present_sizes + extra_sizes

    agg = (
        df.groupby("Size", as_index=False)
        .agg(
            median_salary=("annual_avg_salary", "median"),
            mean_salary=("annual_avg_salary", "mean"),
            job_count=("annual_avg_salary", "count"),
        )
    )
    if agg.empty:
        return _empty_fig("Median Salary by Company Size", height=400)
    agg["label"] = agg.apply(
        lambda r: f"${r['median_salary']:.0f}K\n({int(r['job_count'])})", axis=1
    )
    fig = px.bar(
        agg,
        x="Size",
        y="median_salary",
        category_orders={"Size": ordered},
        color="mean_salary",
        color_continuous_scale="Blues",
        text="label",
        labels={
            "Size": "Company Size",
            "median_salary": "Median Annual Salary ($K)",
            "mean_salary": "Mean Salary ($K)",
        },
        title="Median Salary by Company Size",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_coloraxes(showscale=False)
    return _style_fig(fig, height=400)

"""Data loading, cleaning, and feature engineering utilities for the salary dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "eda_data.csv"

SKILL_COLUMNS: dict[str, str] = {
    "python_yn": "Python",
    "excel": "Excel",
    "aws": "AWS",
    "spark": "Spark",
    "R_yn": "R",
}

ROLE_LABELS: dict[str, str] = {
    "data scientist": "Data Scientist",
    "data engineer": "Data Engineer",
    "analyst": "Data Analyst",
    "mle": "Machine Learning Engineer",
    "manager": "Manager",
    "director": "Director",
    "na": "Other / Unspecified",
}

SENIORITY_LABELS: dict[str, str] = {
    "senior": "Senior",
    "jr": "Junior",
    "na": "Not Specified",
}

COMPANY_SIZE_ORDER: list[str] = [
    "1 to 50 employees",
    "51 to 200 employees",
    "201 to 500 employees",
    "501 to 1000 employees",
    "1001 to 5000 employees",
    "5001 to 10000 employees",
    "10000+ employees",
    "Unknown",
]


def _clean_categorical(series: pd.Series, default: str = "Unknown") -> pd.Series:
    """Normalize sentinel strings like '-1' or 'na' and strip whitespace."""
    cleaned = series.fillna(default).astype(str).str.strip()
    return cleaned.replace({"-1": default, "na": default, "": default, "nan": default})


def load_and_clean_data(source: Path | str | IO[bytes] = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the Glassdoor salary CSV and return a cleaned, standardized DataFrame."""
    df = pd.read_csv(source)

    # Drop unnamed CSV index column if present
    unnamed_cols = [col for col in df.columns if col.startswith("Unnamed:") or col == ""]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    # Standardize numeric columns
    numeric_cols = [
        "Rating",
        "Founded",
        "min_salary",
        "max_salary",
        "avg_salary",
        "age",
        "desc_len",
        "num_comp",
        "hourly",
        "employer_provided",
        "same_state",
        *SKILL_COLUMNS.keys(),
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Rating" in df.columns:
        df["Rating"] = df["Rating"].where(df["Rating"] > 0, np.nan)
    if "age" in df.columns:
        df["age"] = df["age"].where(df["age"] >= 0, np.nan)
    if "Founded" in df.columns:
        df["Founded"] = df["Founded"].where(df["Founded"] > 0, np.nan)

    # Annualize hourly rates (in eda_data.csv, min/max are annualized x2 in $K while avg_salary is hourly)
    if {"hourly", "avg_salary", "min_salary", "max_salary"}.issubset(df.columns):
        is_hourly = df["hourly"].fillna(0) == 1
        df["annual_avg_salary"] = np.where(is_hourly, df["avg_salary"] * 2.0, df["avg_salary"])
        df["annual_min_salary"] = df["min_salary"]
        df["annual_max_salary"] = df["max_salary"]
    else:
        df["annual_avg_salary"] = df.get("avg_salary", np.nan)
        df["annual_min_salary"] = df.get("min_salary", np.nan)
        df["annual_max_salary"] = df.get("max_salary", np.nan)

    df["salary_spread"] = df["annual_max_salary"] - df["annual_min_salary"]

    # Clean categorical text fields
    for col in ["Size", "Sector", "Industry", "Type of ownership", "Revenue", "Location", "Headquarters"]:
        if col in df.columns:
            df[col] = _clean_categorical(df[col])

    if "job_state" in df.columns:
        df["job_state"] = _clean_categorical(df["job_state"], default="Unknown").str.upper()

    if "company_txt" in df.columns:
        df["company_txt"] = _clean_categorical(df["company_txt"], default="Unknown")
    elif "Company Name" in df.columns:
        df["company_txt"] = (
            df["Company Name"].fillna("Unknown").astype(str).str.split("\n").str[0].str.strip()
        )

    if "job_simp" in df.columns:
        raw_role = df["job_simp"].fillna("na").astype(str).str.strip().str.lower()
        df["role_category"] = raw_role.map(ROLE_LABELS).fillna(raw_role.str.title())
    else:
        df["role_category"] = "Other / Unspecified"

    if "seniority" in df.columns:
        raw_sen = df["seniority"].fillna("na").astype(str).str.strip().str.lower()
        df["seniority_label"] = raw_sen.map(SENIORITY_LABELS).fillna(raw_sen.str.title())
    else:
        df["seniority_label"] = "Not Specified"

    # Normalize skill flags to 0/1 ints
    for col in SKILL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int).clip(0, 1)

    if "hourly" in df.columns:
        df["pay_type"] = np.where(df["hourly"] == 1, "Hourly (Annualized)", "Salaried")
    else:
        df["pay_type"] = "Salaried"

    return df


def compute_skill_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute demand count, share, and salary premium for each tracked skill."""
    rows: list[dict[str, object]] = []
    total = len(df)
    if total == 0:
        return pd.DataFrame()

    for col, label in SKILL_COLUMNS.items():
        if col not in df.columns:
            continue
        has_skill = df[col] == 1
        count = int(has_skill.sum())
        avg_with = float(df.loc[has_skill, "annual_avg_salary"].mean()) if count > 0 else np.nan
        avg_without = float(df.loc[~has_skill, "annual_avg_salary"].mean()) if (~has_skill).any() else np.nan
        premium = (
            avg_with - avg_without
            if pd.notna(avg_with) and pd.notna(avg_without)
            else np.nan
        )
        rows.append(
            {
                "skill_col": col,
                "Skill": label,
                "Job Count": count,
                "Share (%)": round(count / total * 100, 1),
                "Avg Salary With ($K)": round(avg_with, 1) if pd.notna(avg_with) else None,
                "Avg Salary Without ($K)": round(avg_without, 1) if pd.notna(avg_without) else None,
                "Salary Premium ($K)": round(premium, 1) if pd.notna(premium) else None,
            }
        )

    return pd.DataFrame(rows).sort_values("Job Count", ascending=False).reset_index(drop=True)

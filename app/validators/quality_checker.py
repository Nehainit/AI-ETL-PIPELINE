"""Data quality checking and profiling."""

from typing import Any
import pandas as pd
import numpy as np


class QualityChecker:
    """Check data quality and generate quality reports."""

    def profile_dataframe(self, df: pd.DataFrame) -> dict[str, Any]:
        """Generate comprehensive data profile."""
        profile = {
            "overview": self._get_overview(df),
            "columns": {},
            "quality_score": 0,
            "issues": [],
        }

        total_score = 0
        for col in df.columns:
            col_profile = self._profile_column(df[col])
            profile["columns"][col] = col_profile
            total_score += col_profile.get("quality_score", 0)

        profile["quality_score"] = round(total_score / len(df.columns), 2) if df.columns.size > 0 else 0
        profile["issues"] = self._identify_issues(profile)

        return profile

    def _get_overview(self, df: pd.DataFrame) -> dict:
        """Get DataFrame overview."""
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            "duplicate_rows": int(df.duplicated().sum()),
            "complete_rows": int((~df.isnull().any(axis=1)).sum()),
            "completeness": round((~df.isnull().any(axis=1)).mean() * 100, 2),
        }

    def _profile_column(self, series: pd.Series) -> dict:
        """Profile a single column."""
        profile = {
            "name": series.name,
            "dtype": str(series.dtype),
            "count": len(series),
            "null_count": int(series.isnull().sum()),
            "null_percentage": round(series.isnull().mean() * 100, 2),
            "unique_count": series.nunique(),
            "unique_percentage": round(series.nunique() / len(series) * 100, 2) if len(series) > 0 else 0,
        }

        # Calculate quality score
        quality_score = 100
        quality_score -= profile["null_percentage"]  # Penalize nulls

        # Add type-specific stats
        if pd.api.types.is_numeric_dtype(series):
            profile.update(self._profile_numeric(series))
        elif pd.api.types.is_datetime64_any_dtype(series):
            profile.update(self._profile_datetime(series))
        else:
            profile.update(self._profile_string(series))
            # Penalize whitespace issues
            if profile.get("whitespace_issues", 0) > 0:
                quality_score -= 5

        profile["quality_score"] = max(0, round(quality_score, 2))
        return profile

    def _profile_numeric(self, series: pd.Series) -> dict:
        """Profile numeric column."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return {"stats_type": "numeric"}

        return {
            "stats_type": "numeric",
            "min": float(non_null.min()),
            "max": float(non_null.max()),
            "mean": round(float(non_null.mean()), 4),
            "median": round(float(non_null.median()), 4),
            "std": round(float(non_null.std()), 4),
            "zeros": int((non_null == 0).sum()),
            "negative": int((non_null < 0).sum()),
        }

    def _profile_datetime(self, series: pd.Series) -> dict:
        """Profile datetime column."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return {"stats_type": "datetime"}

        return {
            "stats_type": "datetime",
            "min": str(non_null.min()),
            "max": str(non_null.max()),
            "range_days": (non_null.max() - non_null.min()).days,
        }

    def _profile_string(self, series: pd.Series) -> dict:
        """Profile string column."""
        non_null = series.dropna().astype(str)
        if len(non_null) == 0:
            return {"stats_type": "string"}

        lengths = non_null.str.len()

        # Check for whitespace issues
        leading_space = non_null.str.match(r'^\s').sum()
        trailing_space = non_null.str.match(r'\s$').sum()

        # Check for empty strings
        empty_strings = (non_null == '').sum()

        return {
            "stats_type": "string",
            "min_length": int(lengths.min()),
            "max_length": int(lengths.max()),
            "avg_length": round(lengths.mean(), 2),
            "empty_strings": int(empty_strings),
            "whitespace_issues": int(leading_space + trailing_space),
        }

    def _identify_issues(self, profile: dict) -> list[dict]:
        """Identify quality issues from profile."""
        issues = []
        overview = profile["overview"]

        # Check for duplicate rows
        if overview["duplicate_rows"] > 0:
            issues.append({
                "severity": "warning",
                "type": "duplicate_rows",
                "message": f"Found {overview['duplicate_rows']} duplicate rows",
                "count": overview["duplicate_rows"],
            })

        # Check each column
        for col_name, col_profile in profile["columns"].items():
            # High null percentage
            if col_profile["null_percentage"] > 50:
                issues.append({
                    "severity": "warning",
                    "type": "high_null_rate",
                    "column": col_name,
                    "message": f"Column has {col_profile['null_percentage']}% null values",
                })

            # Constant column
            if col_profile["unique_count"] == 1 and col_profile["count"] > 1:
                issues.append({
                    "severity": "info",
                    "type": "constant_column",
                    "column": col_name,
                    "message": "Column has only one unique value",
                })

            # All unique (potential ID)
            if col_profile["unique_count"] == col_profile["count"] and col_profile["count"] > 1:
                issues.append({
                    "severity": "info",
                    "type": "all_unique",
                    "column": col_name,
                    "message": "All values are unique (potential ID column)",
                })

            # Whitespace issues
            if col_profile.get("whitespace_issues", 0) > 0:
                issues.append({
                    "severity": "warning",
                    "type": "whitespace_issues",
                    "column": col_name,
                    "message": f"Found {col_profile['whitespace_issues']} values with leading/trailing whitespace",
                })

        return issues

    def compare_datasets(
        self,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        name1: str = "source",
        name2: str = "target",
    ) -> dict:
        """Compare two datasets."""
        comparison = {
            "row_counts": {
                name1: len(df1),
                name2: len(df2),
                "difference": len(df1) - len(df2),
            },
            "column_comparison": {
                "common": list(set(df1.columns) & set(df2.columns)),
                f"only_in_{name1}": list(set(df1.columns) - set(df2.columns)),
                f"only_in_{name2}": list(set(df2.columns) - set(df1.columns)),
            },
            "value_comparison": {},
        }

        # Compare values in common columns
        for col in comparison["column_comparison"]["common"]:
            col_comparison = {
                f"{name1}_nulls": int(df1[col].isnull().sum()),
                f"{name2}_nulls": int(df2[col].isnull().sum()),
                f"{name1}_unique": df1[col].nunique(),
                f"{name2}_unique": df2[col].nunique(),
            }

            # Check if values overlap
            try:
                set1 = set(df1[col].dropna().unique())
                set2 = set(df2[col].dropna().unique())
                col_comparison["overlap_percentage"] = round(
                    len(set1 & set2) / max(len(set1 | set2), 1) * 100, 2
                )
            except Exception:
                col_comparison["overlap_percentage"] = None

            comparison["value_comparison"][col] = col_comparison

        return comparison

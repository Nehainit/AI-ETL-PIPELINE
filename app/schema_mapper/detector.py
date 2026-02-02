"""Automatic schema detection from various data sources."""

import re
from typing import Any
import pandas as pd
import numpy as np

from app.models import ColumnSchema, TableSchema, DataType


class SchemaDetector:
    """Detect schema from data sources automatically."""

    def __init__(self, sample_size: int = 1000):
        self.sample_size = sample_size

    def detect_from_dataframe(self, df: pd.DataFrame, name: str = "dataset") -> TableSchema:
        """Detect schema from a pandas DataFrame."""
        columns = []

        for col in df.columns:
            col_schema = self._analyze_column(df[col], col)
            columns.append(col_schema)

        # Detect potential primary key
        primary_key = self._detect_primary_key(df)

        return TableSchema(
            name=name,
            columns=columns,
            row_count=len(df),
            primary_key=primary_key,
        )

    def _analyze_column(self, series: pd.Series, name: str) -> ColumnSchema:
        """Analyze a single column and detect its schema."""
        # Get non-null values for analysis
        non_null = series.dropna()

        # Detect data type
        data_type = self._detect_data_type(non_null)

        # Get sample values
        sample_values = non_null.head(5).tolist() if len(non_null) > 0 else []

        # Calculate stats
        unique_count = series.nunique()
        null_count = series.isnull().sum()

        # Detect max length for strings
        max_length = None
        if data_type == DataType.STRING and len(non_null) > 0:
            max_length = int(non_null.astype(str).str.len().max())

        # Detect patterns
        pattern = self._detect_pattern(non_null) if data_type == DataType.STRING else None

        return ColumnSchema(
            name=name,
            data_type=data_type,
            nullable=null_count > 0,
            max_length=max_length,
            sample_values=sample_values,
            unique_count=unique_count,
            null_count=int(null_count),
            pattern=pattern,
        )

    def _detect_data_type(self, series: pd.Series) -> DataType:
        """Detect the data type of a series."""
        if len(series) == 0:
            return DataType.UNKNOWN

        # Check pandas dtype first
        dtype = series.dtype

        if pd.api.types.is_integer_dtype(dtype):
            return DataType.INTEGER
        elif pd.api.types.is_float_dtype(dtype):
            return DataType.FLOAT
        elif pd.api.types.is_bool_dtype(dtype):
            return DataType.BOOLEAN
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            return DataType.DATETIME

        # For object dtype, analyze values
        if dtype == object:
            return self._detect_string_type(series)

        return DataType.UNKNOWN

    def _detect_string_type(self, series: pd.Series) -> DataType:
        """Detect specific type for string columns."""
        sample = series.head(100).astype(str)

        # Check if it's a date
        date_patterns = [
            r'^\d{4}-\d{2}-\d{2}$',
            r'^\d{2}/\d{2}/\d{4}$',
            r'^\d{2}-\d{2}-\d{4}$',
        ]
        for pattern in date_patterns:
            if sample.str.match(pattern).mean() > 0.8:
                return DataType.DATE

        # Check if it's a datetime
        datetime_patterns = [
            r'^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}',
        ]
        for pattern in datetime_patterns:
            if sample.str.match(pattern).mean() > 0.8:
                return DataType.DATETIME

        # Check if it's numeric stored as string
        try:
            numeric = pd.to_numeric(sample, errors='coerce')
            if numeric.notna().mean() > 0.9:
                if (numeric % 1 == 0).all():
                    return DataType.INTEGER
                return DataType.FLOAT
        except Exception:
            pass

        # Check for boolean-like values
        bool_values = {'true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n'}
        if sample.str.lower().isin(bool_values).mean() > 0.9:
            return DataType.BOOLEAN

        return DataType.STRING

    def _detect_pattern(self, series: pd.Series) -> str | None:
        """Detect common patterns in string data."""
        if len(series) == 0:
            return None

        sample = series.head(100).astype(str)

        patterns = {
            "email": r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$',
            "phone": r'^[\+]?[(]?[0-9]{1,3}[)]?[-\s\.]?[0-9]{3}[-\s\.]?[0-9]{4,6}$',
            "url": r'^https?://[^\s]+$',
            "ip_address": r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$',
            "uuid": r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
            "credit_card": r'^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$',
            "zip_code": r'^\d{5}(-\d{4})?$',
            "ssn": r'^\d{3}-\d{2}-\d{4}$',
        }

        for pattern_name, regex in patterns.items():
            try:
                if sample.str.match(regex, case=False).mean() > 0.8:
                    return pattern_name
            except Exception:
                continue

        return None

    def _detect_primary_key(self, df: pd.DataFrame) -> list[str] | None:
        """Detect potential primary key columns."""
        candidates = []

        for col in df.columns:
            # Check if column has all unique values
            if df[col].nunique() == len(df) and df[col].notna().all():
                # Prefer columns with 'id' in name
                priority = 0 if 'id' in col.lower() else 1
                candidates.append((col, priority))

        if candidates:
            candidates.sort(key=lambda x: x[1])
            return [candidates[0][0]]

        return None

    def compare_schemas(
        self,
        source: TableSchema,
        target: TableSchema
    ) -> dict[str, Any]:
        """Compare two schemas and identify differences."""
        source_cols = {c.name.lower(): c for c in source.columns}
        target_cols = {c.name.lower(): c for c in target.columns}

        # Find matches, missing, extra
        matched = []
        type_mismatches = []

        for name, col in source_cols.items():
            if name in target_cols:
                matched.append(name)
                target_col = target_cols[name]
                if col.data_type != target_col.data_type:
                    type_mismatches.append({
                        "column": name,
                        "source_type": col.data_type,
                        "target_type": target_col.data_type,
                    })

        missing_in_target = [c for c in source_cols if c not in target_cols]
        extra_in_target = [c for c in target_cols if c not in source_cols]

        return {
            "matched_columns": matched,
            "missing_in_target": missing_in_target,
            "extra_in_target": extra_in_target,
            "type_mismatches": type_mismatches,
            "compatibility_score": len(matched) / max(len(source_cols), 1),
        }

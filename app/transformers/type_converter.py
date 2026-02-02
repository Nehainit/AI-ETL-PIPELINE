"""Type conversion utilities."""

from typing import Any
import pandas as pd
import numpy as np
from datetime import datetime

from app.models import DataType


class TypeConverter:
    """Convert data types between source and target schemas."""

    # Type conversion matrix: (source_type, target_type) -> converter_function
    CONVERTERS = {}

    def __init__(self):
        self._register_converters()

    def _register_converters(self):
        """Register type conversion functions."""
        self.CONVERTERS = {
            # String conversions
            (DataType.INTEGER, DataType.STRING): lambda x: x.astype(str),
            (DataType.FLOAT, DataType.STRING): lambda x: x.astype(str),
            (DataType.BOOLEAN, DataType.STRING): lambda x: x.map({True: 'true', False: 'false'}),
            (DataType.DATE, DataType.STRING): lambda x: pd.to_datetime(x).dt.strftime('%Y-%m-%d'),
            (DataType.DATETIME, DataType.STRING): lambda x: pd.to_datetime(x).dt.strftime('%Y-%m-%d %H:%M:%S'),

            # Integer conversions
            (DataType.STRING, DataType.INTEGER): lambda x: pd.to_numeric(x, errors='coerce').astype('Int64'),
            (DataType.FLOAT, DataType.INTEGER): lambda x: x.round().astype('Int64'),
            (DataType.BOOLEAN, DataType.INTEGER): lambda x: x.astype(int),

            # Float conversions
            (DataType.STRING, DataType.FLOAT): lambda x: pd.to_numeric(x, errors='coerce'),
            (DataType.INTEGER, DataType.FLOAT): lambda x: x.astype(float),

            # Boolean conversions
            (DataType.STRING, DataType.BOOLEAN): self._string_to_bool,
            (DataType.INTEGER, DataType.BOOLEAN): lambda x: x.astype(bool),

            # Date conversions
            (DataType.STRING, DataType.DATE): lambda x: pd.to_datetime(x, errors='coerce').dt.date,
            (DataType.DATETIME, DataType.DATE): lambda x: pd.to_datetime(x).dt.date,

            # Datetime conversions
            (DataType.STRING, DataType.DATETIME): lambda x: pd.to_datetime(x, errors='coerce'),
            (DataType.DATE, DataType.DATETIME): lambda x: pd.to_datetime(x),
        }

    def _string_to_bool(self, series: pd.Series) -> pd.Series:
        """Convert string values to boolean."""
        true_values = {'true', 'yes', '1', 't', 'y', 'on'}
        false_values = {'false', 'no', '0', 'f', 'n', 'off'}

        def convert(val):
            if pd.isna(val):
                return None
            val_lower = str(val).lower().strip()
            if val_lower in true_values:
                return True
            elif val_lower in false_values:
                return False
            return None

        return series.apply(convert)

    def convert(
        self,
        series: pd.Series,
        source_type: DataType,
        target_type: DataType,
    ) -> pd.Series:
        """Convert a series from source type to target type."""
        if source_type == target_type:
            return series

        converter = self.CONVERTERS.get((source_type, target_type))

        if converter:
            try:
                return converter(series)
            except Exception as e:
                raise ValueError(f"Conversion from {source_type} to {target_type} failed: {e}")
        else:
            raise ValueError(f"No converter available from {source_type} to {target_type}")

    def can_convert(self, source_type: DataType, target_type: DataType) -> bool:
        """Check if conversion is possible."""
        return source_type == target_type or (source_type, target_type) in self.CONVERTERS

    def get_conversion_path(
        self,
        source_type: DataType,
        target_type: DataType,
    ) -> list[DataType] | None:
        """Find a conversion path between types."""
        if source_type == target_type:
            return [source_type]

        if (source_type, target_type) in self.CONVERTERS:
            return [source_type, target_type]

        # Try to find intermediate type
        for intermediate in DataType:
            if (source_type, intermediate) in self.CONVERTERS:
                if (intermediate, target_type) in self.CONVERTERS:
                    return [source_type, intermediate, target_type]

        return None

    def convert_with_stats(
        self,
        series: pd.Series,
        source_type: DataType,
        target_type: DataType,
    ) -> tuple[pd.Series, dict]:
        """Convert with statistics about the conversion."""
        original_count = len(series)
        original_nulls = series.isnull().sum()

        converted = self.convert(series, source_type, target_type)

        new_nulls = converted.isnull().sum()
        conversion_failures = new_nulls - original_nulls

        stats = {
            "total_rows": original_count,
            "original_nulls": int(original_nulls),
            "new_nulls": int(new_nulls),
            "conversion_failures": int(conversion_failures),
            "success_rate": round((original_count - conversion_failures) / original_count * 100, 2),
        }

        return converted, stats

    def suggest_type(self, series: pd.Series) -> DataType:
        """Suggest the best data type for a series."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return DataType.STRING

        # Check for boolean
        unique_vals = set(str(v).lower() for v in non_null.unique())
        bool_vals = {'true', 'false', 'yes', 'no', '1', '0', 't', 'f'}
        if unique_vals.issubset(bool_vals):
            return DataType.BOOLEAN

        # Check for numeric
        try:
            numeric = pd.to_numeric(non_null, errors='coerce')
            if numeric.notna().mean() > 0.9:
                if (numeric.dropna() % 1 == 0).all():
                    return DataType.INTEGER
                return DataType.FLOAT
        except Exception:
            pass

        # Check for datetime
        try:
            dt = pd.to_datetime(non_null, errors='coerce')
            if dt.notna().mean() > 0.9:
                # Check if time component exists
                if (dt.dropna().dt.time != datetime.min.time()).any():
                    return DataType.DATETIME
                return DataType.DATE
        except Exception:
            pass

        return DataType.STRING

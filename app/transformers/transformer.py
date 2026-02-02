"""Data transformation engine."""

from typing import Any, Callable
import pandas as pd
import numpy as np

from app.models import TransformationRule, SchemaMapping


class DataTransformer:
    """Apply transformations to data based on rules."""

    def __init__(self):
        self._custom_functions: dict[str, Callable] = {}
        self._register_builtin_functions()

    def _register_builtin_functions(self):
        """Register built-in transformation functions."""
        self._custom_functions = {
            "upper": lambda x: x.str.upper() if hasattr(x, 'str') else x,
            "lower": lambda x: x.str.lower() if hasattr(x, 'str') else x,
            "title": lambda x: x.str.title() if hasattr(x, 'str') else x,
            "strip": lambda x: x.str.strip() if hasattr(x, 'str') else x,
            "trim": lambda x: x.str.strip() if hasattr(x, 'str') else x,
            "to_int": lambda x: pd.to_numeric(x, errors='coerce').astype('Int64'),
            "to_float": lambda x: pd.to_numeric(x, errors='coerce'),
            "to_string": lambda x: x.astype(str),
            "to_date": lambda x: pd.to_datetime(x, errors='coerce').dt.date,
            "to_datetime": lambda x: pd.to_datetime(x, errors='coerce'),
            "null_to_empty": lambda x: x.fillna(''),
            "null_to_zero": lambda x: x.fillna(0),
            "extract_email_domain": lambda x: x.str.extract(r'@(.+)$')[0] if hasattr(x, 'str') else x,
            "extract_year": lambda x: pd.to_datetime(x, errors='coerce').dt.year,
            "extract_month": lambda x: pd.to_datetime(x, errors='coerce').dt.month,
            "hash_value": lambda x: x.apply(lambda v: hash(str(v)) if pd.notna(v) else None),
        }

    def register_function(self, name: str, func: Callable):
        """Register a custom transformation function."""
        self._custom_functions[name] = func

    def apply_mapping(
        self,
        df: pd.DataFrame,
        mapping: SchemaMapping,
    ) -> pd.DataFrame:
        """Apply schema mapping to transform source to target format."""
        result = pd.DataFrame()

        for col_mapping in mapping.column_mappings:
            source_col = col_mapping.source_column
            target_col = col_mapping.target_column

            if source_col not in df.columns:
                continue

            # Apply transformation if specified
            if col_mapping.transformation:
                result[target_col] = self._apply_expression(
                    df, col_mapping.transformation
                )
            else:
                result[target_col] = df[source_col]

        return result

    def apply_rules(
        self,
        df: pd.DataFrame,
        rules: list[TransformationRule],
    ) -> pd.DataFrame:
        """Apply transformation rules to DataFrame."""
        result = df.copy()

        for rule in rules:
            try:
                result = self._apply_rule(result, rule)
            except Exception as e:
                print(f"Error applying rule '{rule.name}': {e}")
                continue

        return result

    def _apply_rule(
        self,
        df: pd.DataFrame,
        rule: TransformationRule,
    ) -> pd.DataFrame:
        """Apply a single transformation rule."""
        result = df.copy()

        if rule.transformation_type == "rename":
            # Simple rename
            if rule.source_columns and rule.source_columns[0] in result.columns:
                result = result.rename(columns={rule.source_columns[0]: rule.target_column})

        elif rule.transformation_type == "convert":
            # Type conversion
            if rule.source_columns and rule.source_columns[0] in result.columns:
                result[rule.target_column] = self._apply_expression(
                    result, rule.expression, rule.source_columns[0]
                )

        elif rule.transformation_type == "combine":
            # Combine multiple columns
            result[rule.target_column] = self._apply_expression(
                result, rule.expression
            )

        elif rule.transformation_type == "split":
            # Split column into multiple
            if rule.source_columns and rule.source_columns[0] in result.columns:
                result[rule.target_column] = self._apply_expression(
                    result, rule.expression, rule.source_columns[0]
                )

        elif rule.transformation_type == "compute":
            # Computed column
            result[rule.target_column] = self._apply_expression(
                result, rule.expression
            )

        return result

    def _apply_expression(
        self,
        df: pd.DataFrame,
        expression: str,
        default_column: str | None = None,
    ) -> pd.Series:
        """Apply a transformation expression."""
        expression = expression.strip()

        # Check for built-in function
        if expression in self._custom_functions:
            if default_column and default_column in df.columns:
                return self._custom_functions[expression](df[default_column])
            return df.iloc[:, 0]  # Fallback to first column

        # Check for function call syntax: function_name(column)
        if "(" in expression and ")" in expression:
            func_match = expression.split("(")
            func_name = func_match[0].strip()
            if func_name in self._custom_functions:
                col_name = func_match[1].rstrip(")").strip()
                if col_name in df.columns:
                    return self._custom_functions[func_name](df[col_name])

        # Try pandas eval for complex expressions
        try:
            return df.eval(expression)
        except Exception:
            pass

        # Try direct column reference
        if expression in df.columns:
            return df[expression]

        # Try Python eval with DataFrame context (careful with security)
        try:
            local_vars = {col: df[col] for col in df.columns}
            local_vars['pd'] = pd
            local_vars['np'] = np
            return eval(expression, {"__builtins__": {}}, local_vars)
        except Exception as e:
            raise ValueError(f"Could not apply expression '{expression}': {e}")

    def concat_columns(
        self,
        df: pd.DataFrame,
        columns: list[str],
        separator: str = " ",
        target_column: str = "combined",
    ) -> pd.DataFrame:
        """Concatenate multiple columns."""
        result = df.copy()
        valid_cols = [c for c in columns if c in df.columns]
        if valid_cols:
            result[target_column] = df[valid_cols].astype(str).agg(separator.join, axis=1)
        return result

    def split_column(
        self,
        df: pd.DataFrame,
        column: str,
        separator: str,
        new_columns: list[str],
    ) -> pd.DataFrame:
        """Split a column into multiple columns."""
        result = df.copy()
        if column in df.columns:
            split_data = df[column].astype(str).str.split(separator, expand=True)
            for i, new_col in enumerate(new_columns):
                if i < split_data.shape[1]:
                    result[new_col] = split_data[i]
        return result

    def apply_conditional(
        self,
        df: pd.DataFrame,
        condition: str,
        true_value: Any,
        false_value: Any,
        target_column: str,
    ) -> pd.DataFrame:
        """Apply conditional transformation."""
        result = df.copy()
        mask = df.eval(condition)
        result[target_column] = np.where(mask, true_value, false_value)
        return result

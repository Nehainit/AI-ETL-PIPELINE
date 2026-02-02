"""Data validation engine."""

from typing import Any, Callable
import pandas as pd
import numpy as np
import re

from app.models import ValidationResult, TableSchema, DataType


class DataValidator:
    """Validate data against schema and custom rules."""

    def __init__(self):
        self._custom_validators: dict[str, Callable] = {}
        self._register_builtin_validators()

    def _register_builtin_validators(self):
        """Register built-in validators."""
        self._custom_validators = {
            "not_null": lambda x: x.notna(),
            "unique": lambda x: ~x.duplicated(),
            "positive": lambda x: pd.to_numeric(x, errors='coerce') > 0,
            "non_negative": lambda x: pd.to_numeric(x, errors='coerce') >= 0,
            "is_email": lambda x: x.astype(str).str.match(r'^[^@]+@[^@]+\.[^@]+$'),
            "is_url": lambda x: x.astype(str).str.match(r'^https?://'),
            "is_date": lambda x: pd.to_datetime(x, errors='coerce').notna(),
            "no_whitespace": lambda x: ~x.astype(str).str.contains(r'^\s|\s$'),
            "alphanumeric": lambda x: x.astype(str).str.match(r'^[a-zA-Z0-9]+$'),
        }

    def register_validator(self, name: str, func: Callable):
        """Register a custom validator."""
        self._custom_validators[name] = func

    def validate_against_schema(
        self,
        df: pd.DataFrame,
        schema: TableSchema,
    ) -> ValidationResult:
        """Validate DataFrame against a schema."""
        errors = []
        warnings = []
        stats = {
            "total_rows": len(df),
            "columns_checked": 0,
            "columns_passed": 0,
        }

        for col_schema in schema.columns:
            if col_schema.name not in df.columns:
                errors.append({
                    "type": "missing_column",
                    "column": col_schema.name,
                    "message": f"Required column '{col_schema.name}' is missing",
                })
                continue

            stats["columns_checked"] += 1
            col = df[col_schema.name]
            col_errors = []

            # Check nullability
            if not col_schema.nullable and col.isnull().any():
                null_count = col.isnull().sum()
                col_errors.append({
                    "type": "null_values",
                    "column": col_schema.name,
                    "message": f"Column has {null_count} null values but is not nullable",
                    "count": int(null_count),
                })

            # Check data type
            type_check = self._check_data_type(col, col_schema.data_type)
            if not type_check["valid"]:
                col_errors.append({
                    "type": "type_mismatch",
                    "column": col_schema.name,
                    "expected": col_schema.data_type.value,
                    "message": type_check["message"],
                    "invalid_count": type_check.get("invalid_count", 0),
                })

            # Check max length for strings
            if col_schema.max_length and col_schema.data_type == DataType.STRING:
                over_length = col.astype(str).str.len() > col_schema.max_length
                if over_length.any():
                    col_errors.append({
                        "type": "max_length_exceeded",
                        "column": col_schema.name,
                        "max_length": col_schema.max_length,
                        "count": int(over_length.sum()),
                    })

            # Check pattern if specified
            if col_schema.pattern:
                pattern_errors = self._check_pattern(col, col_schema.pattern)
                if pattern_errors:
                    warnings.append(pattern_errors)

            if col_errors:
                errors.extend(col_errors)
            else:
                stats["columns_passed"] += 1

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            stats=stats,
        )

    def _check_data_type(self, series: pd.Series, expected_type: DataType) -> dict:
        """Check if series matches expected data type."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return {"valid": True}

        if expected_type == DataType.INTEGER:
            try:
                numeric = pd.to_numeric(non_null, errors='coerce')
                invalid = numeric.isna() | (numeric != numeric.round())
                invalid_count = invalid.sum()
                if invalid_count > 0:
                    return {
                        "valid": False,
                        "message": f"{invalid_count} values are not valid integers",
                        "invalid_count": int(invalid_count),
                    }
            except Exception:
                return {"valid": False, "message": "Cannot convert to integer"}

        elif expected_type == DataType.FLOAT:
            try:
                numeric = pd.to_numeric(non_null, errors='coerce')
                invalid_count = numeric.isna().sum()
                if invalid_count > 0:
                    return {
                        "valid": False,
                        "message": f"{invalid_count} values are not valid numbers",
                        "invalid_count": int(invalid_count),
                    }
            except Exception:
                return {"valid": False, "message": "Cannot convert to float"}

        elif expected_type == DataType.DATE or expected_type == DataType.DATETIME:
            try:
                parsed = pd.to_datetime(non_null, errors='coerce')
                invalid_count = parsed.isna().sum()
                if invalid_count > 0:
                    return {
                        "valid": False,
                        "message": f"{invalid_count} values are not valid dates",
                        "invalid_count": int(invalid_count),
                    }
            except Exception:
                return {"valid": False, "message": "Cannot convert to date"}

        elif expected_type == DataType.BOOLEAN:
            bool_values = {'true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n'}
            str_vals = non_null.astype(str).str.lower()
            invalid = ~str_vals.isin(bool_values)
            invalid_count = invalid.sum()
            if invalid_count > 0:
                return {
                    "valid": False,
                    "message": f"{invalid_count} values are not valid booleans",
                    "invalid_count": int(invalid_count),
                }

        return {"valid": True}

    def _check_pattern(self, series: pd.Series, pattern_name: str) -> dict | None:
        """Check if values match expected pattern."""
        patterns = {
            "email": r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$',
            "phone": r'^[\+]?[(]?[0-9]{1,3}[)]?[-\s\.]?[0-9]{3}[-\s\.]?[0-9]{4,6}$',
            "url": r'^https?://[^\s]+$',
            "uuid": r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        }

        regex = patterns.get(pattern_name)
        if not regex:
            return None

        non_null = series.dropna().astype(str)
        matches = non_null.str.match(regex, case=False)
        invalid_count = (~matches).sum()

        if invalid_count > 0:
            return {
                "type": "pattern_mismatch",
                "column": series.name,
                "pattern": pattern_name,
                "invalid_count": int(invalid_count),
                "message": f"{invalid_count} values don't match {pattern_name} pattern",
            }

        return None

    def validate_with_rules(
        self,
        df: pd.DataFrame,
        rules: list[dict],
    ) -> ValidationResult:
        """Validate DataFrame with custom rules."""
        errors = []
        warnings = []

        for rule in rules:
            rule_name = rule.get("name", "unnamed")
            column = rule.get("column")
            validator = rule.get("validator")
            params = rule.get("params", {})
            severity = rule.get("severity", "error")

            if column and column not in df.columns:
                errors.append({
                    "type": "missing_column",
                    "rule": rule_name,
                    "column": column,
                })
                continue

            # Get validator function
            if validator in self._custom_validators:
                validator_func = self._custom_validators[validator]
            elif callable(validator):
                validator_func = validator
            else:
                continue

            # Apply validation
            try:
                if column:
                    result = validator_func(df[column])
                else:
                    result = validator_func(df)

                invalid_count = (~result).sum()
                if invalid_count > 0:
                    issue = {
                        "type": "validation_failed",
                        "rule": rule_name,
                        "column": column,
                        "invalid_count": int(invalid_count),
                        "message": rule.get("message", f"Validation '{rule_name}' failed"),
                    }
                    if severity == "error":
                        errors.append(issue)
                    else:
                        warnings.append(issue)

            except Exception as e:
                errors.append({
                    "type": "validation_error",
                    "rule": rule_name,
                    "message": str(e),
                })

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            stats={"rules_checked": len(rules)},
        )

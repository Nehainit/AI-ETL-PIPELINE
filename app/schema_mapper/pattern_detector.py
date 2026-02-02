"""Advanced pattern detection for data columns."""

import re
from typing import Any
from collections import Counter
import pandas as pd


class PatternDetector:
    """Detect patterns and semantic types in data."""

    # Common regex patterns
    PATTERNS = {
        "email": r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$',
        "phone_us": r'^(\+1)?[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$',
        "phone_intl": r'^\+?[1-9]\d{1,14}$',
        "url": r'^https?://[^\s]+$',
        "ip_v4": r'^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$',
        "uuid": r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        "credit_card": r'^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$',
        "zip_us": r'^\d{5}(-\d{4})?$',
        "zip_uk": r'^[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}$',
        "ssn": r'^\d{3}-\d{2}-\d{4}$',
        "date_iso": r'^\d{4}-\d{2}-\d{2}$',
        "date_us": r'^\d{2}/\d{2}/\d{4}$',
        "datetime_iso": r'^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}',
        "currency_us": r'^\$[\d,]+\.?\d*$',
        "percentage": r'^\d+\.?\d*%$',
        "latitude": r'^-?([1-8]?\d(\.\d+)?|90(\.0+)?)$',
        "longitude": r'^-?(180(\.0+)?|((1[0-7]\d)|([1-9]?\d))(\.\d+)?)$',
        "mac_address": r'^([0-9A-Fa-f]{2}[:-]){5}([0-9A-Fa-f]{2})$',
        "hex_color": r'^#?([A-Fa-f0-9]{6}|[A-Fa-f0-9]{3})$',
        "json_object": r'^\{.*\}$',
        "json_array": r'^\[.*\]$',
    }

    # Semantic type indicators based on column names
    NAME_INDICATORS = {
        "email": ["email", "e_mail", "e-mail", "mail"],
        "phone": ["phone", "tel", "mobile", "cell", "fax"],
        "name": ["name", "first_name", "last_name", "full_name", "fname", "lname"],
        "address": ["address", "street", "city", "state", "country", "zip", "postal"],
        "date": ["date", "day", "created", "updated", "modified", "birth", "dob"],
        "time": ["time", "hour", "minute", "timestamp"],
        "money": ["price", "cost", "amount", "revenue", "salary", "fee", "total"],
        "id": ["id", "uuid", "guid", "key", "code"],
        "count": ["count", "quantity", "qty", "num", "number"],
        "flag": ["is_", "has_", "can_", "flag", "active", "enabled", "deleted"],
        "url": ["url", "link", "href", "website", "uri"],
        "description": ["description", "desc", "comment", "note", "text", "content"],
    }

    def detect_all_patterns(self, series: pd.Series) -> dict[str, Any]:
        """Detect all patterns in a series."""
        results = {
            "regex_patterns": self._detect_regex_patterns(series),
            "semantic_type": self._detect_semantic_type(series),
            "format_info": self._detect_format_info(series),
            "value_distribution": self._analyze_distribution(series),
        }
        return results

    def _detect_regex_patterns(self, series: pd.Series) -> list[dict]:
        """Detect regex pattern matches."""
        if len(series) == 0:
            return []

        sample = series.dropna().head(500).astype(str)
        if len(sample) == 0:
            return []

        matches = []
        for pattern_name, regex in self.PATTERNS.items():
            try:
                match_rate = sample.str.match(regex, case=False).mean()
                if match_rate > 0.7:
                    matches.append({
                        "pattern": pattern_name,
                        "match_rate": round(match_rate, 3),
                        "regex": regex,
                    })
            except Exception:
                continue

        return sorted(matches, key=lambda x: x["match_rate"], reverse=True)

    def _detect_semantic_type(self, series: pd.Series) -> str | None:
        """Detect semantic type from column name and values."""
        col_name = series.name.lower() if series.name else ""

        # Check column name indicators
        for sem_type, indicators in self.NAME_INDICATORS.items():
            for indicator in indicators:
                if indicator in col_name:
                    return sem_type

        # Check based on regex patterns
        patterns = self._detect_regex_patterns(series)
        if patterns:
            pattern_to_semantic = {
                "email": "email",
                "phone_us": "phone",
                "phone_intl": "phone",
                "url": "url",
                "uuid": "id",
                "date_iso": "date",
                "date_us": "date",
                "datetime_iso": "datetime",
                "currency_us": "money",
                "percentage": "percentage",
            }
            for p in patterns:
                if p["pattern"] in pattern_to_semantic:
                    return pattern_to_semantic[p["pattern"]]

        return None

    def _detect_format_info(self, series: pd.Series) -> dict:
        """Detect format information for string columns."""
        sample = series.dropna().astype(str)
        if len(sample) == 0:
            return {}

        lengths = sample.str.len()

        # Detect common separators
        separators = {}
        for sep in [",", ";", "|", "\t", "-", "_", " "]:
            sep_counts = sample.str.count(re.escape(sep))
            if sep_counts.mean() > 0.5:
                separators[sep] = {
                    "avg_count": round(sep_counts.mean(), 2),
                    "consistent": sep_counts.std() < 0.5,
                }

        # Detect case pattern
        case_pattern = "mixed"
        if sample.str.isupper().mean() > 0.9:
            case_pattern = "upper"
        elif sample.str.islower().mean() > 0.9:
            case_pattern = "lower"
        elif sample.str.istitle().mean() > 0.9:
            case_pattern = "title"

        return {
            "min_length": int(lengths.min()),
            "max_length": int(lengths.max()),
            "avg_length": round(lengths.mean(), 1),
            "fixed_length": lengths.std() == 0,
            "separators": separators,
            "case_pattern": case_pattern,
        }

    def _analyze_distribution(self, series: pd.Series) -> dict:
        """Analyze value distribution."""
        total = len(series)
        null_count = series.isnull().sum()
        unique_count = series.nunique()

        # Cardinality assessment
        if unique_count == total:
            cardinality = "unique"
        elif unique_count == 1:
            cardinality = "constant"
        elif unique_count < 10:
            cardinality = "low"
        elif unique_count < 100:
            cardinality = "medium"
        else:
            cardinality = "high"

        # Most common values
        top_values = []
        if unique_count < 50:
            value_counts = series.value_counts().head(10)
            for val, count in value_counts.items():
                top_values.append({
                    "value": str(val)[:50],
                    "count": int(count),
                    "percentage": round(count / total * 100, 1),
                })

        return {
            "total_count": total,
            "null_count": int(null_count),
            "null_percentage": round(null_count / total * 100, 1) if total > 0 else 0,
            "unique_count": unique_count,
            "unique_percentage": round(unique_count / total * 100, 1) if total > 0 else 0,
            "cardinality": cardinality,
            "top_values": top_values,
        }

    def find_similar_columns(
        self,
        source_col: pd.Series,
        target_columns: dict[str, pd.Series],
        threshold: float = 0.6,
    ) -> list[dict]:
        """Find similar columns based on pattern and value similarity."""
        source_patterns = self.detect_all_patterns(source_col)
        source_name = source_col.name.lower() if source_col.name else ""

        similarities = []

        for target_name, target_col in target_columns.items():
            target_name_lower = target_name.lower()
            score = 0.0
            reasons = []

            # Name similarity
            if source_name == target_name_lower:
                score += 0.4
                reasons.append("exact_name_match")
            elif source_name in target_name_lower or target_name_lower in source_name:
                score += 0.2
                reasons.append("partial_name_match")

            # Pattern similarity
            target_patterns = self.detect_all_patterns(target_col)
            source_regex = set(p["pattern"] for p in source_patterns.get("regex_patterns", []))
            target_regex = set(p["pattern"] for p in target_patterns.get("regex_patterns", []))

            if source_regex and source_regex == target_regex:
                score += 0.3
                reasons.append("same_pattern")

            # Semantic type similarity
            if (source_patterns.get("semantic_type") and
                source_patterns["semantic_type"] == target_patterns.get("semantic_type")):
                score += 0.2
                reasons.append("same_semantic_type")

            # Data type similarity
            if source_col.dtype == target_col.dtype:
                score += 0.1
                reasons.append("same_dtype")

            if score >= threshold:
                similarities.append({
                    "column": target_name,
                    "score": round(score, 2),
                    "reasons": reasons,
                })

        return sorted(similarities, key=lambda x: x["score"], reverse=True)

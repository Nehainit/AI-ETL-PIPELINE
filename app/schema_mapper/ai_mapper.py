"""AI-powered schema mapping using LLMs."""

import json
from typing import Any

from app.config import get_settings
from app.models import (
    TableSchema,
    SchemaMapping,
    ColumnMapping,
    TransformationRule,
)


class AISchemaMapper:
    """Use LLMs to intelligently map schemas between sources."""

    def __init__(self):
        self.settings = get_settings()
        self._client = None

    def _get_client(self):
        """Get LLM client."""
        if self._client:
            return self._client

        if self.settings.llm_provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        else:
            import openai
            self._client = openai.OpenAI(api_key=self.settings.openai_api_key)

        return self._client

    def _call_llm(self, prompt: str, system: str = "") -> str:
        """Make LLM API call."""
        client = self._get_client()

        if self.settings.llm_provider == "anthropic":
            response = client.messages.create(
                model=self.settings.llm_model,
                max_tokens=4000,
                system=system,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        else:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = client.chat.completions.create(
                model=self.settings.llm_model,
                max_tokens=4000,
                messages=messages
            )
            return response.choices[0].message.content

    def generate_mapping(
        self,
        source_schema: TableSchema,
        target_schema: TableSchema,
    ) -> SchemaMapping:
        """Generate column mappings between source and target schemas."""
        system = """You are a data engineering expert specializing in schema mapping and ETL.
Your task is to analyze source and target schemas and suggest the best column mappings.
Consider:
- Column names (exact matches, similar names, abbreviations)
- Data types (compatible types, needed conversions)
- Sample values (what the data looks like)
- Common patterns (email, phone, dates)
- Business context (what the column likely represents)

Return your response as valid JSON only."""

        source_info = self._schema_to_prompt(source_schema)
        target_info = self._schema_to_prompt(target_schema)

        prompt = f"""Analyze these schemas and generate column mappings.

SOURCE SCHEMA ({source_schema.name}):
{source_info}

TARGET SCHEMA ({target_schema.name}):
{target_info}

Generate mappings as a JSON object with this structure:
{{
    "mappings": [
        {{
            "source_column": "column_name",
            "target_column": "column_name",
            "confidence": 0.95,
            "transformation": null or "SQL/Python expression if needed",
            "reasoning": "Why this mapping makes sense"
        }}
    ],
    "unmapped_source": ["columns that couldn't be mapped"],
    "unmapped_target": ["target columns without a source"]
}}

Return ONLY valid JSON, no other text."""

        response = self._call_llm(prompt, system)

        # Parse response
        try:
            # Clean response
            response = response.strip()
            if response.startswith("```"):
                response = response.split("```")[1]
                if response.startswith("json"):
                    response = response[4:]

            data = json.loads(response)

            mappings = [
                ColumnMapping(**m) for m in data.get("mappings", [])
            ]

            return SchemaMapping(
                source_schema=source_schema,
                target_schema=target_schema,
                column_mappings=mappings,
                unmapped_source=data.get("unmapped_source", []),
                unmapped_target=data.get("unmapped_target", []),
            )

        except (json.JSONDecodeError, TypeError) as e:
            # Return empty mapping on parse failure
            return SchemaMapping(
                source_schema=source_schema,
                target_schema=target_schema,
                column_mappings=[],
                unmapped_source=[c.name for c in source_schema.columns],
                unmapped_target=[c.name for c in target_schema.columns],
            )

    def generate_transformations(
        self,
        mapping: SchemaMapping,
        natural_language_rules: list[str] | None = None,
    ) -> list[TransformationRule]:
        """Generate transformation rules from mappings and natural language."""
        system = """You are a data transformation expert. Generate SQL/Python transformation rules
for ETL pipelines. Return valid JSON only."""

        # Build context from mappings
        mapping_context = []
        for m in mapping.column_mappings:
            mapping_context.append({
                "source": m.source_column,
                "target": m.target_column,
                "existing_transform": m.transformation,
            })

        prompt = f"""Generate transformation rules for this ETL pipeline.

COLUMN MAPPINGS:
{json.dumps(mapping_context, indent=2)}

SOURCE SCHEMA:
{self._schema_to_prompt(mapping.source_schema)}

TARGET SCHEMA:
{self._schema_to_prompt(mapping.target_schema)}

{f"ADDITIONAL RULES (natural language):" if natural_language_rules else ""}
{chr(10).join(f"- {r}" for r in (natural_language_rules or []))}

Generate transformation rules as JSON array:
[
    {{
        "name": "rule_name",
        "description": "What this rule does",
        "source_columns": ["col1", "col2"],
        "target_column": "target_col",
        "transformation_type": "rename|convert|combine|split|compute",
        "expression": "SQL or Python expression",
        "validation": "Optional validation expression"
    }}
]

Include rules for:
1. Data type conversions where needed
2. Column renames
3. Any transformations from the mappings
4. Rules from natural language instructions

Return ONLY valid JSON array."""

        response = self._call_llm(prompt, system)

        try:
            response = response.strip()
            if response.startswith("```"):
                response = response.split("```")[1]
                if response.startswith("json"):
                    response = response[4:]

            rules_data = json.loads(response)
            return [TransformationRule(**r) for r in rules_data]

        except (json.JSONDecodeError, TypeError):
            return []

    def suggest_data_fixes(
        self,
        column_name: str,
        sample_values: list[Any],
        target_type: str,
        errors: list[str],
    ) -> dict[str, Any]:
        """Suggest fixes for data quality issues."""
        system = "You are a data quality expert. Suggest fixes for data issues. Return JSON only."

        prompt = f"""Analyze this data quality issue and suggest fixes.

COLUMN: {column_name}
TARGET TYPE: {target_type}
SAMPLE VALUES: {sample_values[:10]}
ERRORS: {errors[:5]}

Suggest fixes as JSON:
{{
    "issue_summary": "Brief description of the issue",
    "suggested_fixes": [
        {{
            "fix_type": "transform|replace|default|filter",
            "expression": "SQL/Python expression",
            "description": "What this fix does"
        }}
    ],
    "confidence": 0.0-1.0
}}

Return ONLY valid JSON."""

        response = self._call_llm(prompt, system)

        try:
            response = response.strip()
            if response.startswith("```"):
                response = response.split("```")[1]
                if response.startswith("json"):
                    response = response[4:]
            return json.loads(response)
        except (json.JSONDecodeError, TypeError):
            return {"issue_summary": "Could not analyze", "suggested_fixes": [], "confidence": 0}

    def explain_mapping(self, mapping: SchemaMapping) -> str:
        """Generate human-readable explanation of the mapping."""
        system = "You are a technical writer explaining data mappings to stakeholders."

        mappings_summary = []
        for m in mapping.column_mappings:
            mappings_summary.append(f"- {m.source_column} → {m.target_column} ({m.confidence:.0%})")

        prompt = f"""Explain this schema mapping in plain English.

SOURCE: {mapping.source_schema.name} ({len(mapping.source_schema.columns)} columns)
TARGET: {mapping.target_schema.name} ({len(mapping.target_schema.columns)} columns)

MAPPINGS:
{chr(10).join(mappings_summary)}

UNMAPPED SOURCE COLUMNS: {mapping.unmapped_source}
UNMAPPED TARGET COLUMNS: {mapping.unmapped_target}

Write a brief (2-3 paragraphs) explanation suitable for a non-technical stakeholder.
Cover:
1. Overall compatibility
2. Key mappings
3. Potential issues or missing data"""

        return self._call_llm(prompt, system)

    def _schema_to_prompt(self, schema: TableSchema) -> str:
        """Convert schema to prompt-friendly format."""
        lines = [f"Table: {schema.name} ({schema.row_count} rows)"]
        lines.append("Columns:")

        for col in schema.columns:
            parts = [f"  - {col.name}: {col.data_type.value}"]
            if col.pattern:
                parts.append(f"(pattern: {col.pattern})")
            if col.sample_values:
                samples = str(col.sample_values[:3])
                if len(samples) > 50:
                    samples = samples[:50] + "..."
                parts.append(f"samples: {samples}")
            lines.append(" ".join(parts))

        if schema.primary_key:
            lines.append(f"Primary Key: {schema.primary_key}")

        return "\n".join(lines)

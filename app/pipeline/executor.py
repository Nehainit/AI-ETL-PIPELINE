"""Pipeline execution engine."""

import uuid
from datetime import datetime
from typing import Any, Callable
import pandas as pd

from app.models import (
    PipelineConfig,
    PipelineRun,
    PipelineStatus,
    ValidationResult,
)
from app.config import get_settings
from app.schema_mapper import SchemaDetector, AISchemaMapper
from app.transformers import DataTransformer
from app.validators import DataValidator, QualityChecker
from app.connectors import SourceConnector, TargetConnector


class PipelineExecutor:
    """Execute ETL pipelines."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.settings = get_settings()

        # Initialize components
        self.schema_detector = SchemaDetector()
        self.ai_mapper = AISchemaMapper()
        self.transformer = DataTransformer()
        self.validator = DataValidator()
        self.quality_checker = QualityChecker()

        # Callbacks
        self._on_progress: Callable | None = None
        self._on_error: Callable | None = None

        # Current run state
        self._current_run: PipelineRun | None = None

    def set_callbacks(
        self,
        on_progress: Callable | None = None,
        on_error: Callable | None = None,
    ):
        """Set callback functions for progress and errors."""
        self._on_progress = on_progress
        self._on_error = on_error

    def execute(self) -> PipelineRun:
        """Execute the full ETL pipeline."""
        run_id = str(uuid.uuid4())
        self._current_run = PipelineRun(
            run_id=run_id,
            pipeline_name=self.config.name,
            status=PipelineStatus.RUNNING,
            started_at=datetime.now(),
        )

        try:
            # Step 1: Extract
            self._report_progress("Extracting data from source...")
            source_df = self._extract()
            self._current_run.metrics["source_rows"] = len(source_df)

            # Step 2: Detect/map schema if not provided
            if not self.config.schema_mapping:
                self._report_progress("Detecting schemas and generating mappings...")
                self.config.schema_mapping = self._generate_mapping(source_df)

            # Step 3: Transform
            self._report_progress("Applying transformations...")
            transformed_df = self._transform(source_df)
            self._current_run.metrics["transformed_rows"] = len(transformed_df)

            # Step 4: Validate
            if self.config.validate_data:
                self._report_progress("Validating data...")
                validation = self._validate(transformed_df)
                self._current_run.metrics["validation"] = {
                    "is_valid": validation.is_valid,
                    "error_count": len(validation.errors),
                }
                if not validation.is_valid:
                    self._report_progress(f"Validation warnings: {len(validation.errors)} issues found")

            # Step 5: Load
            self._report_progress("Loading data to target...")
            rows_loaded = self._load(transformed_df)
            self._current_run.rows_processed = rows_loaded

            # Complete
            self._current_run.status = PipelineStatus.COMPLETED
            self._current_run.completed_at = datetime.now()
            self._report_progress("Pipeline completed successfully!")

        except Exception as e:
            self._current_run.status = PipelineStatus.FAILED
            self._current_run.error_message = str(e)
            self._current_run.completed_at = datetime.now()
            if self._on_error:
                self._on_error(e)
            raise

        return self._current_run

    def _extract(self) -> pd.DataFrame:
        """Extract data from source."""
        source = SourceConnector(self.config.source)
        return source.extract()

    def _generate_mapping(self, source_df: pd.DataFrame):
        """Generate schema mapping using AI."""
        # Detect source schema
        source_schema = self.schema_detector.detect_from_dataframe(
            source_df, self.config.source.name
        )

        # Get target schema (from connector or detect)
        target = TargetConnector(self.config.target)
        target_schema = target.get_schema()

        if not target_schema:
            # If no target schema, return source as-is
            return None

        # Use AI to map schemas
        mapping = self.ai_mapper.generate_mapping(source_schema, target_schema)
        return mapping

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply transformations."""
        result = df.copy()

        # Apply schema mapping
        if self.config.schema_mapping:
            result = self.transformer.apply_mapping(result, self.config.schema_mapping)

        # Apply additional transformation rules
        if self.config.transformations:
            result = self.transformer.apply_rules(result, self.config.transformations)

        return result

    def _validate(self, df: pd.DataFrame) -> ValidationResult:
        """Validate transformed data."""
        if self.config.schema_mapping:
            return self.validator.validate_against_schema(
                df, self.config.schema_mapping.target_schema
            )
        return ValidationResult(is_valid=True, errors=[], warnings=[], stats={})

    def _load(self, df: pd.DataFrame) -> int:
        """Load data to target."""
        target = TargetConnector(self.config.target)
        return target.load(df, batch_size=self.config.batch_size)

    def _report_progress(self, message: str):
        """Report progress via callback."""
        if self._on_progress:
            self._on_progress(message)

    def preview(self, rows: int = 10) -> dict[str, Any]:
        """Preview pipeline execution without loading."""
        result = {
            "source_preview": None,
            "transformed_preview": None,
            "mapping_explanation": None,
            "quality_report": None,
        }

        # Extract sample
        source = SourceConnector(self.config.source)
        source_df = source.extract(limit=rows * 10)
        result["source_preview"] = source_df.head(rows).to_dict(orient="records")

        # Generate mapping
        source_schema = self.schema_detector.detect_from_dataframe(
            source_df, self.config.source.name
        )
        result["source_schema"] = {
            "name": source_schema.name,
            "columns": [
                {"name": c.name, "type": c.data_type.value, "nullable": c.nullable}
                for c in source_schema.columns
            ],
            "row_count": source_schema.row_count,
        }

        # Transform preview
        if self.config.schema_mapping:
            transformed = self.transformer.apply_mapping(source_df, self.config.schema_mapping)
            result["transformed_preview"] = transformed.head(rows).to_dict(orient="records")

            # Get mapping explanation
            result["mapping_explanation"] = self.ai_mapper.explain_mapping(
                self.config.schema_mapping
            )

        # Quality report
        result["quality_report"] = self.quality_checker.profile_dataframe(source_df)

        return result

    def dry_run(self) -> dict[str, Any]:
        """Perform a dry run - validate everything without loading."""
        result = {
            "would_process_rows": 0,
            "schema_mapping": None,
            "transformations": [],
            "validation_preview": None,
            "estimated_issues": [],
        }

        # Extract
        source = SourceConnector(self.config.source)
        source_df = source.extract()
        result["would_process_rows"] = len(source_df)

        # Schema mapping
        if not self.config.schema_mapping:
            mapping = self._generate_mapping(source_df)
            self.config.schema_mapping = mapping

        if self.config.schema_mapping:
            result["schema_mapping"] = {
                "mapped_columns": len(self.config.schema_mapping.column_mappings),
                "unmapped_source": self.config.schema_mapping.unmapped_source,
                "unmapped_target": self.config.schema_mapping.unmapped_target,
            }

        # Transform sample
        sample_df = source_df.head(1000)
        transformed = self._transform(sample_df)

        # Validate sample
        validation = self._validate(transformed)
        result["validation_preview"] = {
            "sample_valid": validation.is_valid,
            "sample_errors": validation.errors[:5],
            "sample_warnings": validation.warnings[:5],
        }

        return result

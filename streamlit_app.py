"""Streamlit UI for AI-Powered ETL Pipeline."""

import streamlit as st
import pandas as pd
from pathlib import Path
import json

import sys
sys.path.insert(0, str(Path(__file__).parent))

from app.models import DataSourceConfig, DataSourceType, PipelineConfig
from app.schema_mapper import SchemaDetector, AISchemaMapper, PatternDetector
from app.transformers import DataTransformer
from app.validators import DataValidator, QualityChecker

# Page config
st.set_page_config(
    page_title="AI-Powered ETL Pipeline",
    page_icon="🔄",
    layout="wide",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(135deg, #00d4aa 0%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .mapping-card {
        background: #f0f9ff;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #3b82f6;
    }
    .confidence-high { color: #16a34a; }
    .confidence-medium { color: #ca8a04; }
    .confidence-low { color: #dc2626; }
</style>
""", unsafe_allow_html=True)


def main():
    st.markdown('<p class="main-header">🔄 AI-Powered ETL Pipeline</p>', unsafe_allow_html=True)
    st.markdown("Intelligent schema detection, AI-driven column mapping, and automated transformations")

    # Initialize session state
    if "source_df" not in st.session_state:
        st.session_state.source_df = None
    if "target_df" not in st.session_state:
        st.session_state.target_df = None
    if "mapping" not in st.session_state:
        st.session_state.mapping = None

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("1. Source Data")
        source_file = st.file_uploader("Upload source CSV", type=["csv"], key="source")
        if source_file:
            st.session_state.source_df = pd.read_csv(source_file)
            st.success(f"✅ Loaded {len(st.session_state.source_df)} rows")

        st.subheader("2. Target Schema")
        target_option = st.radio(
            "Target schema source:",
            ["Upload target CSV", "Define manually", "Auto-detect"],
        )

        if target_option == "Upload target CSV":
            target_file = st.file_uploader("Upload target CSV", type=["csv"], key="target")
            if target_file:
                st.session_state.target_df = pd.read_csv(target_file)
                st.success(f"✅ Target schema loaded")

        st.divider()

        generate_btn = st.button("🧠 Generate AI Mapping", type="primary", use_container_width=True)

    # Main content
    tabs = st.tabs(["📊 Source Analysis", "🎯 Schema Mapping", "⚡ Transformations", "✅ Validation"])

    with tabs[0]:  # Source Analysis
        st.subheader("Source Data Analysis")

        if st.session_state.source_df is not None:
            df = st.session_state.source_df

            # Overview metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Rows", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                completeness = (1 - df.isnull().sum().sum() / df.size) * 100
                st.metric("Completeness", f"{completeness:.1f}%")
            with col4:
                duplicates = df.duplicated().sum()
                st.metric("Duplicates", duplicates)

            # Data preview
            st.subheader("Data Preview")
            st.dataframe(df.head(100), use_container_width=True)

            # Schema detection
            st.subheader("Detected Schema")
            detector = SchemaDetector()
            schema = detector.detect_from_dataframe(df, "source")

            schema_data = []
            for col in schema.columns:
                schema_data.append({
                    "Column": col.name,
                    "Type": col.data_type.value,
                    "Nullable": "Yes" if col.nullable else "No",
                    "Unique Values": col.unique_count,
                    "Null Count": col.null_count,
                    "Pattern": col.pattern or "-",
                })

            st.dataframe(pd.DataFrame(schema_data), use_container_width=True)

            # Quality report
            with st.expander("📋 Quality Report"):
                qc = QualityChecker()
                report = qc.profile_dataframe(df)

                st.write(f"**Overall Quality Score:** {report['quality_score']}/100")

                if report["issues"]:
                    st.warning(f"Found {len(report['issues'])} quality issues:")
                    for issue in report["issues"]:
                        st.write(f"- [{issue['severity'].upper()}] {issue['message']}")
        else:
            st.info("👈 Upload a source CSV file to begin")

    with tabs[1]:  # Schema Mapping
        st.subheader("AI-Powered Schema Mapping")

        if generate_btn and st.session_state.source_df is not None:
            with st.spinner("🧠 AI is analyzing schemas and generating mappings..."):
                try:
                    detector = SchemaDetector()
                    ai_mapper = AISchemaMapper()

                    source_schema = detector.detect_from_dataframe(
                        st.session_state.source_df, "source"
                    )

                    if st.session_state.target_df is not None:
                        target_schema = detector.detect_from_dataframe(
                            st.session_state.target_df, "target"
                        )
                    else:
                        # Use source as target for demo
                        target_schema = source_schema

                    st.session_state.mapping = ai_mapper.generate_mapping(
                        source_schema, target_schema
                    )
                    st.success("✅ Mapping generated successfully!")

                except Exception as e:
                    st.error(f"Error generating mapping: {e}")

        if st.session_state.mapping:
            mapping = st.session_state.mapping

            # Summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Mapped Columns", len(mapping.column_mappings))
            with col2:
                st.metric("Unmapped Source", len(mapping.unmapped_source))
            with col3:
                avg_confidence = sum(m.confidence for m in mapping.column_mappings) / max(len(mapping.column_mappings), 1)
                st.metric("Avg Confidence", f"{avg_confidence:.0%}")

            # Mapping details
            st.subheader("Column Mappings")
            for m in mapping.column_mappings:
                confidence_class = (
                    "confidence-high" if m.confidence >= 0.8 else
                    "confidence-medium" if m.confidence >= 0.5 else
                    "confidence-low"
                )

                st.markdown(f"""
                <div class="mapping-card">
                    <strong>{m.source_column}</strong> → <strong>{m.target_column}</strong>
                    <span class="{confidence_class}" style="float: right;">
                        Confidence: {m.confidence:.0%}
                    </span>
                    <br><small>{m.reasoning}</small>
                    {f"<br><code>{m.transformation}</code>" if m.transformation else ""}
                </div>
                """, unsafe_allow_html=True)

            # Unmapped columns
            if mapping.unmapped_source:
                st.warning(f"⚠️ Unmapped source columns: {', '.join(mapping.unmapped_source)}")

            if mapping.unmapped_target:
                st.warning(f"⚠️ Unmapped target columns: {', '.join(mapping.unmapped_target)}")

        elif st.session_state.source_df is not None:
            st.info("Click 'Generate AI Mapping' to create schema mappings")
        else:
            st.info("Upload source and target data first")

    with tabs[2]:  # Transformations
        st.subheader("Data Transformations")

        if st.session_state.mapping and st.session_state.source_df is not None:
            st.write("**Preview transformed data:**")

            transformer = DataTransformer()
            try:
                transformed = transformer.apply_mapping(
                    st.session_state.source_df.head(100),
                    st.session_state.mapping
                )
                st.dataframe(transformed, use_container_width=True)

                # Download button
                csv = transformed.to_csv(index=False)
                st.download_button(
                    "📥 Download Transformed Data",
                    csv,
                    "transformed_data.csv",
                    "text/csv",
                )
            except Exception as e:
                st.error(f"Transformation error: {e}")

            # Custom transformation rules
            st.subheader("Add Custom Transformations")
            with st.expander("➕ Add transformation rule"):
                rule_type = st.selectbox(
                    "Transformation type",
                    ["Convert type", "Rename column", "Combine columns", "Custom expression"]
                )
                st.text_input("Expression or value")
                st.button("Add Rule")
        else:
            st.info("Generate a schema mapping first")

    with tabs[3]:  # Validation
        st.subheader("Data Validation")

        if st.session_state.source_df is not None:
            validator = DataValidator()
            detector = SchemaDetector()

            schema = detector.detect_from_dataframe(st.session_state.source_df, "source")
            result = validator.validate_against_schema(st.session_state.source_df, schema)

            if result.is_valid:
                st.success("✅ All validations passed!")
            else:
                st.error(f"❌ Found {len(result.errors)} validation errors")

            # Show errors
            if result.errors:
                st.subheader("Validation Errors")
                for error in result.errors:
                    st.error(f"**{error.get('column', 'General')}**: {error.get('message', str(error))}")

            # Show warnings
            if result.warnings:
                st.subheader("Warnings")
                for warning in result.warnings:
                    st.warning(f"**{warning.get('column', 'General')}**: {warning.get('message', str(warning))}")

            # Stats
            st.subheader("Validation Statistics")
            st.json(result.stats)
        else:
            st.info("Upload data to run validations")


if __name__ == "__main__":
    main()

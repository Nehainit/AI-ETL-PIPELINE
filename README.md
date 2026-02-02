# 🔄 AI-Powered ETL Pipeline with Smart Schema Mapping

An intelligent ETL system that uses LLMs to automatically detect schemas, map columns between different data sources, and generate transformation rules - eliminating hours of manual mapping work.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![AI](https://img.shields.io/badge/AI-Claude%20%2F%20GPT--4-purple.svg)

## 🎯 Problem Solved

Data migration and ETL projects typically require:
- **Manual schema analysis** (hours of comparing column names and types)
- **Guessing column mappings** (is "cust_id" the same as "customer_id"?)
- **Writing transformation rules** (converting data types, formats, etc.)
- **Debugging data quality issues** (why did 1000 rows fail?)

**This tool automates all of that using AI.**

## ✨ Features

### 🧠 AI-Powered Schema Mapping
- Automatically detects data types, patterns, and semantic meaning
- Uses LLM to intelligently match columns between source and target
- Generates transformation rules from natural language instructions

### 📊 Smart Schema Detection
- Auto-detects data types (int, float, date, boolean, etc.)
- Identifies patterns (email, phone, URL, UUID, etc.)
- Finds potential primary keys and relationships

### ⚡ Transformation Engine
- Built-in type converters
- Custom transformation functions
- Natural language to transformation rules

### ✅ Data Validation
- Schema validation
- Data quality checks
- Anomaly detection

## 🏗️ Architecture

```
Source Data → Schema Detection → AI Mapping → Transformations → Validation → Target
     ↓              ↓                ↓              ↓              ↓
   CSV/DB     Analyze columns    LLM matches    Apply rules    Check quality
              Detect patterns    columns with   Type convert   Profile data
              Find types         confidence     Clean data     Report issues
```

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/ai-etl-pipeline.git
cd ai-etl-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Add your ANTHROPIC_API_KEY or OPENAI_API_KEY

# Run Streamlit app
streamlit run streamlit_app.py
```

## 📖 Usage

### Via Streamlit UI

1. Upload source CSV
2. Upload target CSV (or let AI infer schema)
3. Click "Generate AI Mapping"
4. Review suggested mappings
5. Download transformed data

### Via Python

```python
from app.schema_mapper import SchemaDetector, AISchemaMapper
from app.transformers import DataTransformer
import pandas as pd

# Load data
source_df = pd.read_csv("source.csv")
target_df = pd.read_csv("target.csv")

# Detect schemas
detector = SchemaDetector()
source_schema = detector.detect_from_dataframe(source_df, "source")
target_schema = detector.detect_from_dataframe(target_df, "target")

# Generate AI mapping
ai_mapper = AISchemaMapper()
mapping = ai_mapper.generate_mapping(source_schema, target_schema)

# Review mappings
for m in mapping.column_mappings:
    print(f"{m.source_column} → {m.target_column} ({m.confidence:.0%})")
    print(f"  Reason: {m.reasoning}")

# Apply transformations
transformer = DataTransformer()
result = transformer.apply_mapping(source_df, mapping)

# Save
result.to_csv("output.csv", index=False)
```

### Natural Language Transformations

```python
# Generate transformation rules from plain English
rules = ai_mapper.generate_transformations(
    mapping,
    natural_language_rules=[
        "Combine first_name and last_name into full_name",
        "Convert all phone numbers to E.164 format",
        "Set status to 'inactive' where total_purchases is 0",
    ]
)
```

## 📁 Project Structure

```
ai-etl-pipeline/
├── app/
│   ├── schema_mapper/       # Schema detection & AI mapping
│   │   ├── detector.py      # Auto-detect schemas from data
│   │   ├── ai_mapper.py     # LLM-powered column mapping
│   │   └── pattern_detector.py  # Regex pattern detection
│   ├── transformers/        # Data transformation
│   │   ├── transformer.py   # Apply transformation rules
│   │   └── type_converter.py  # Type conversion utilities
│   ├── validators/          # Data validation
│   │   ├── validator.py     # Schema & rule validation
│   │   └── quality_checker.py  # Data quality profiling
│   ├── pipeline/            # Pipeline execution
│   │   ├── executor.py      # Run full ETL pipeline
│   │   └── monitor.py       # Track pipeline metrics
│   └── connectors/          # Data source connectors
├── sample_data/             # Example datasets
├── streamlit_app.py         # UI application
└── requirements.txt
```

## 🎨 Example Output

### Schema Detection
```
Column: email_address
  Type: string
  Pattern: email
  Nullable: false
  Sample: ['john@email.com', 'jane@email.com']
```

### AI Mapping
```
Source: cust_id → Target: customer_id
  Confidence: 95%
  Reason: Both are unique identifiers for customers,
          same semantic meaning, compatible integer types

Source: full_name → Target: first_name, last_name
  Confidence: 88%
  Reason: Source combines names, target separates them
  Transformation: SPLIT(full_name, ' ', 1), SPLIT(full_name, ' ', 2)
```

## 🔧 Configuration

| Variable | Description | Required |
|----------|-------------|----------|
| `ANTHROPIC_API_KEY` | Claude API key | Yes* |
| `OPENAI_API_KEY` | OpenAI API key | Yes* |
| `SOURCE_DATABASE_URL` | Source DB connection | No |
| `TARGET_DATABASE_URL` | Target DB connection | No |

*At least one LLM API key required

## 📊 Supported Data Sources

- **Databases**: PostgreSQL, MySQL
- **Files**: CSV, JSON, Excel
- **APIs**: REST endpoints

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📄 License

MIT License

## 🙏 Built With

- [Pandas](https://pandas.pydata.org/) - Data manipulation
- [Anthropic Claude](https://anthropic.com/) - AI mapping
- [Streamlit](https://streamlit.io/) - UI
- [SQLAlchemy](https://www.sqlalchemy.org/) - Database connectivity

"""Source data connectors."""

from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

from app.models import DataSourceConfig, DataSourceType


class SourceConnector:
    """Connect to and extract data from various sources."""

    def __init__(self, config: DataSourceConfig):
        self.config = config

    def extract(self, limit: int | None = None) -> pd.DataFrame:
        """Extract data from the source."""
        extractors = {
            DataSourceType.POSTGRESQL: self._extract_database,
            DataSourceType.MYSQL: self._extract_database,
            DataSourceType.CSV: self._extract_csv,
            DataSourceType.JSON: self._extract_json,
            DataSourceType.EXCEL: self._extract_excel,
            DataSourceType.API: self._extract_api,
        }

        extractor = extractors.get(self.config.type)
        if not extractor:
            raise ValueError(f"Unsupported source type: {self.config.type}")

        df = extractor(limit)
        return df

    def _extract_database(self, limit: int | None = None) -> pd.DataFrame:
        """Extract from SQL database."""
        if not self.config.connection_string:
            raise ValueError("Connection string required for database source")

        engine = create_engine(self.config.connection_string)

        # Build query
        if self.config.query:
            query = self.config.query
        elif self.config.table_name:
            query = f"SELECT * FROM {self.config.table_name}"
        else:
            raise ValueError("Either query or table_name required")

        if limit:
            query = f"SELECT * FROM ({query}) AS subq LIMIT {limit}"

        with engine.connect() as conn:
            df = pd.read_sql(text(query), conn)

        engine.dispose()
        return df

    def _extract_csv(self, limit: int | None = None) -> pd.DataFrame:
        """Extract from CSV file."""
        if not self.config.file_path:
            raise ValueError("File path required for CSV source")

        path = Path(self.config.file_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        return pd.read_csv(path, nrows=limit)

    def _extract_json(self, limit: int | None = None) -> pd.DataFrame:
        """Extract from JSON file."""
        if not self.config.file_path:
            raise ValueError("File path required for JSON source")

        path = Path(self.config.file_path)
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {path}")

        df = pd.read_json(path)
        if limit:
            df = df.head(limit)
        return df

    def _extract_excel(self, limit: int | None = None) -> pd.DataFrame:
        """Extract from Excel file."""
        if not self.config.file_path:
            raise ValueError("File path required for Excel source")

        path = Path(self.config.file_path)
        if not path.exists():
            raise FileNotFoundError(f"Excel file not found: {path}")

        df = pd.read_excel(path, nrows=limit)
        return df

    def _extract_api(self, limit: int | None = None) -> pd.DataFrame:
        """Extract from REST API."""
        import httpx

        if not self.config.connection_string:
            raise ValueError("API URL required for API source")

        response = httpx.get(self.config.connection_string, timeout=30)
        response.raise_for_status()
        data = response.json()

        # Handle common response formats
        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, dict):
            if "data" in data:
                df = pd.DataFrame(data["data"])
            elif "results" in data:
                df = pd.DataFrame(data["results"])
            else:
                df = pd.DataFrame([data])
        else:
            raise ValueError("Unexpected API response format")

        if limit:
            df = df.head(limit)

        return df

    def get_row_count(self) -> int:
        """Get total row count without loading all data."""
        if self.config.type in [DataSourceType.POSTGRESQL, DataSourceType.MYSQL]:
            if not self.config.connection_string:
                return 0

            engine = create_engine(self.config.connection_string)
            table = self.config.table_name or "unknown"

            with engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                count = result.scalar()

            engine.dispose()
            return count or 0

        elif self.config.type == DataSourceType.CSV:
            if not self.config.file_path:
                return 0
            # Count lines without loading file
            with open(self.config.file_path) as f:
                return sum(1 for _ in f) - 1  # Subtract header

        return 0

    def test_connection(self) -> bool:
        """Test if source is accessible."""
        try:
            self.extract(limit=1)
            return True
        except Exception:
            return False

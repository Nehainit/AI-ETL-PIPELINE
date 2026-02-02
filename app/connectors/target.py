"""Target data connectors."""

from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text, inspect

from app.models import DataSourceConfig, DataSourceType, TableSchema, ColumnSchema, DataType


class TargetConnector:
    """Connect to and load data into various targets."""

    def __init__(self, config: DataSourceConfig):
        self.config = config

    def load(self, df: pd.DataFrame, batch_size: int = 1000) -> int:
        """Load data to the target."""
        loaders = {
            DataSourceType.POSTGRESQL: self._load_database,
            DataSourceType.MYSQL: self._load_database,
            DataSourceType.CSV: self._load_csv,
            DataSourceType.JSON: self._load_json,
            DataSourceType.EXCEL: self._load_excel,
        }

        loader = loaders.get(self.config.type)
        if not loader:
            raise ValueError(f"Unsupported target type: {self.config.type}")

        return loader(df, batch_size)

    def _load_database(self, df: pd.DataFrame, batch_size: int) -> int:
        """Load to SQL database."""
        if not self.config.connection_string:
            raise ValueError("Connection string required for database target")

        if not self.config.table_name:
            raise ValueError("Table name required for database target")

        engine = create_engine(self.config.connection_string)

        # Load in batches
        total_loaded = 0
        for i in range(0, len(df), batch_size):
            batch = df.iloc[i:i + batch_size]
            batch.to_sql(
                self.config.table_name,
                engine,
                if_exists="append",
                index=False,
            )
            total_loaded += len(batch)

        engine.dispose()
        return total_loaded

    def _load_csv(self, df: pd.DataFrame, batch_size: int) -> int:
        """Load to CSV file."""
        if not self.config.file_path:
            raise ValueError("File path required for CSV target")

        path = Path(self.config.file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(path, index=False)
        return len(df)

    def _load_json(self, df: pd.DataFrame, batch_size: int) -> int:
        """Load to JSON file."""
        if not self.config.file_path:
            raise ValueError("File path required for JSON target")

        path = Path(self.config.file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        df.to_json(path, orient="records", indent=2)
        return len(df)

    def _load_excel(self, df: pd.DataFrame, batch_size: int) -> int:
        """Load to Excel file."""
        if not self.config.file_path:
            raise ValueError("File path required for Excel target")

        path = Path(self.config.file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        df.to_excel(path, index=False)
        return len(df)

    def get_schema(self) -> TableSchema | None:
        """Get schema from target if it exists."""
        if self.config.type in [DataSourceType.POSTGRESQL, DataSourceType.MYSQL]:
            return self._get_database_schema()
        return None

    def _get_database_schema(self) -> TableSchema | None:
        """Get schema from database table."""
        if not self.config.connection_string or not self.config.table_name:
            return None

        engine = create_engine(self.config.connection_string)
        inspector = inspect(engine)

        # Check if table exists
        if self.config.table_name not in inspector.get_table_names():
            engine.dispose()
            return None

        columns = []
        for col in inspector.get_columns(self.config.table_name):
            # Map SQL types to our DataType enum
            sql_type = str(col["type"]).upper()
            if "INT" in sql_type:
                data_type = DataType.INTEGER
            elif "FLOAT" in sql_type or "DOUBLE" in sql_type or "NUMERIC" in sql_type:
                data_type = DataType.FLOAT
            elif "BOOL" in sql_type:
                data_type = DataType.BOOLEAN
            elif "DATE" in sql_type and "TIME" not in sql_type:
                data_type = DataType.DATE
            elif "TIME" in sql_type or "TIMESTAMP" in sql_type:
                data_type = DataType.DATETIME
            else:
                data_type = DataType.STRING

            columns.append(ColumnSchema(
                name=col["name"],
                data_type=data_type,
                nullable=col.get("nullable", True),
            ))

        # Get row count
        with engine.connect() as conn:
            result = conn.execute(text(f"SELECT COUNT(*) FROM {self.config.table_name}"))
            row_count = result.scalar() or 0

        # Get primary key
        pk_constraint = inspector.get_pk_constraint(self.config.table_name)
        primary_key = pk_constraint.get("constrained_columns") if pk_constraint else None

        engine.dispose()

        return TableSchema(
            name=self.config.table_name,
            columns=columns,
            row_count=row_count,
            primary_key=primary_key,
        )

    def truncate(self) -> bool:
        """Truncate target table (database only)."""
        if self.config.type not in [DataSourceType.POSTGRESQL, DataSourceType.MYSQL]:
            return False

        if not self.config.connection_string or not self.config.table_name:
            return False

        engine = create_engine(self.config.connection_string)
        with engine.connect() as conn:
            conn.execute(text(f"TRUNCATE TABLE {self.config.table_name}"))
            conn.commit()
        engine.dispose()

        return True

    def test_connection(self) -> bool:
        """Test if target is accessible."""
        try:
            if self.config.type in [DataSourceType.POSTGRESQL, DataSourceType.MYSQL]:
                engine = create_engine(self.config.connection_string)
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                engine.dispose()
            elif self.config.type in [DataSourceType.CSV, DataSourceType.JSON, DataSourceType.EXCEL]:
                path = Path(self.config.file_path)
                path.parent.mkdir(parents=True, exist_ok=True)
            return True
        except Exception:
            return False

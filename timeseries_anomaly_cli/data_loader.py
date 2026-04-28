import pandas as pd
from typing import Optional, Union, List


class DataLoader:
    """Time series data loader for CSV files."""
    
    def __init__(
        self,
        timestamp_col: Optional[str] = None,
        value_col: Optional[str] = None,
        timestamp_format: Optional[str] = None,
    ):
        """
        Initialize the data loader.
        
        Args:
            timestamp_col: Name of the timestamp column. If None, will attempt to auto-detect.
            value_col: Name of the value column. If None, will use all numeric columns.
            timestamp_format: Format string for parsing timestamps.
        """
        self.timestamp_col = timestamp_col
        self.value_col = value_col
        self.timestamp_format = timestamp_format
    
    def load(self, filepath: str) -> pd.DataFrame:
        """
        Load time series data from CSV file.
        
        Args:
            filepath: Path to the CSV file.
            
        Returns:
            DataFrame with timestamp as index and value columns.
            
        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If required columns are missing or data is invalid.
        """
        try:
            df = pd.read_csv(filepath)
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {filepath}")
        except Exception as e:
            raise ValueError(f"Failed to read CSV file: {str(e)}")
        
        df = self._process_dataframe(df)
        return df
    
    def _process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process the DataFrame: handle timestamps and select value columns."""
        df = df.copy()
        
        timestamp_col = self._detect_timestamp_column(df)
        if timestamp_col:
            df = self._parse_timestamps(df, timestamp_col)
        
        value_cols = self._select_value_columns(df, timestamp_col)
        
        if not value_cols:
            raise ValueError("No numeric value columns found in the data")
        
        result_df = df[value_cols].copy()
        
        if timestamp_col and timestamp_col in df.columns:
            result_df.index = df[timestamp_col]
        elif isinstance(df.index, pd.DatetimeIndex):
            result_df.index = df.index
        
        return result_df
    
    def _detect_timestamp_column(self, df: pd.DataFrame) -> Optional[str]:
        """Detect timestamp column if not explicitly specified."""
        if self.timestamp_col:
            if self.timestamp_col not in df.columns:
                raise ValueError(f"Timestamp column '{self.timestamp_col}' not found in data")
            return self.timestamp_col
        
        timestamp_keywords = ['timestamp', 'time', 'date', 'datetime', 'ts', 'dt']
        
        for col in df.columns:
            col_lower = col.lower()
            for keyword in timestamp_keywords:
                if keyword in col_lower:
                    try:
                        pd.to_datetime(df[col], format=self.timestamp_format)
                        return col
                    except (ValueError, TypeError):
                        continue
        
        for col in df.columns:
            try:
                pd.to_datetime(df[col], format=self.timestamp_format)
                return col
            except (ValueError, TypeError):
                continue
        
        return None
    
    def _parse_timestamps(self, df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
        """Parse timestamp column to datetime."""
        try:
            df[timestamp_col] = pd.to_datetime(
                df[timestamp_col], 
                format=self.timestamp_format
            )
        except Exception as e:
            raise ValueError(f"Failed to parse timestamp column '{timestamp_col}': {str(e)}")
        
        return df
    
    def _select_value_columns(
        self, 
        df: pd.DataFrame, 
        timestamp_col: Optional[str]
    ) -> List[str]:
        """Select value columns from DataFrame."""
        if self.value_col:
            if self.value_col not in df.columns:
                raise ValueError(f"Value column '{self.value_col}' not found in data")
            return [self.value_col]
        
        exclude_cols = set()
        if timestamp_col:
            exclude_cols.add(timestamp_col)
        
        value_cols = []
        for col in df.columns:
            if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col]):
                value_cols.append(col)
        
        return value_cols

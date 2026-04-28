import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os

from timeseries_anomaly_cli.data_loader import DataLoader


class TestDataLoader:
    """Tests for DataLoader class."""
    
    @pytest.fixture
    def sample_csv_path(self):
        """Fixture for sample CSV file path."""
        return Path(__file__).parent / "test_data" / "sample_timeseries.csv"
    
    @pytest.fixture
    def temp_csv_file(self):
        """Fixture to create temporary CSV files."""
        temp_files = []
        
        def _create_temp_csv(content: str):
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                f.write(content)
                temp_files.append(f.name)
                return f.name
        
        yield _create_temp_csv
        
        for f in temp_files:
            if os.path.exists(f):
                os.unlink(f)
    
    def test_load_valid_csv(self, sample_csv_path):
        """Test loading a valid CSV file."""
        loader = DataLoader()
        df = loader.load(str(sample_csv_path))
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 24
        assert 'value' in df.columns
    
    def test_load_with_specific_timestamp_col(self, sample_csv_path):
        """Test loading with explicit timestamp column."""
        loader = DataLoader(timestamp_col='timestamp')
        df = loader.load(str(sample_csv_path))
        
        assert isinstance(df.index, pd.DatetimeIndex)
    
    def test_load_with_specific_value_col(self, sample_csv_path):
        """Test loading with explicit value column."""
        loader = DataLoader(value_col='value')
        df = loader.load(str(sample_csv_path))
        
        assert list(df.columns) == ['value']
    
    def test_load_file_not_found(self):
        """Test loading non-existent file raises error."""
        loader = DataLoader()
        
        with pytest.raises(FileNotFoundError):
            loader.load("non_existent_file_12345.csv")
    
    def test_load_invalid_timestamp_col(self, temp_csv_file):
        """Test loading with non-existent timestamp column raises error."""
        csv_content = """value
1.0
2.0
3.0
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader(timestamp_col='nonexistent_col')
        
        with pytest.raises(ValueError, match="Timestamp column.*not found"):
            loader.load(csv_path)
    
    def test_load_invalid_value_col(self, temp_csv_file):
        """Test loading with non-existent value column raises error."""
        csv_content = """timestamp,value
2024-01-01,1.0
2024-01-02,2.0
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader(value_col='nonexistent_col')
        
        with pytest.raises(ValueError, match="Value column.*not found"):
            loader.load(csv_path)
    
    def test_load_no_numeric_columns(self, temp_csv_file):
        """Test loading data with no numeric columns raises error."""
        csv_content = """timestamp,category
2024-01-01,A
2024-01-02,B
2024-01-03,C
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader()
        
        with pytest.raises(ValueError, match="No numeric value columns found"):
            loader.load(csv_path)
    
    def test_load_with_timestamp_format(self, temp_csv_file):
        """Test loading with custom timestamp format."""
        csv_content = """ts,value
01/01/2024 00:00,10.0
01/01/2024 01:00,11.0
01/01/2024 02:00,12.0
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader(
            timestamp_col='ts',
            timestamp_format='%m/%d/%Y %H:%M'
        )
        df = loader.load(csv_path)
        
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.index[0] == pd.Timestamp('2024-01-01 00:00:00')
    
    def test_detect_timestamp_column(self, temp_csv_file):
        """Test automatic timestamp column detection."""
        csv_content = """time,value
2024-01-01 00:00:00,10.0
2024-01-01 01:00:00,11.0
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader()
        df = loader.load(csv_path)
        
        assert isinstance(df.index, pd.DatetimeIndex)
    
    def test_select_value_columns(self, temp_csv_file):
        """Test value column selection."""
        csv_content = """timestamp,value1,value2,category
2024-01-01,10.0,20.0,A
2024-01-02,11.0,21.0,B
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader()
        df = loader.load(csv_path)
        
        assert 'value1' in df.columns
        assert 'value2' in df.columns
        assert 'category' not in df.columns
    
    def test_load_with_missing_values(self, temp_csv_file):
        """Test loading CSV with missing values."""
        csv_content = """timestamp,value
2024-01-01 00:00:00,10.0
2024-01-01 01:00:00,
2024-01-01 02:00:00,12.0
2024-01-01 03:00:00,
2024-01-01 04:00:00,14.0
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader()
        df = loader.load(csv_path)
        
        assert 'value' in df.columns
        assert len(df) == 5
        assert df['value'].isna().sum() == 2
    
    def test_load_with_nan_missing_values(self, temp_csv_file):
        """Test loading CSV with explicit NaN values."""
        csv_content = """timestamp,value
2024-01-01 00:00:00,10.0
2024-01-01 01:00:00,NaN
2024-01-01 02:00:00,12.0
2024-01-01 03:00:00,
2024-01-01 04:00:00,14.0
"""
        csv_path = temp_csv_file(csv_content)
        
        loader = DataLoader()
        df = loader.load(csv_path)
        
        assert 'value' in df.columns
        assert df['value'].isna().sum() >= 2

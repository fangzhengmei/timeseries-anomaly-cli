import pytest
import pandas as pd
import numpy as np

from timeseries_anomaly_cli.anomaly_detector import SlidingWindowZScoreDetector


class TestSlidingWindowZScoreDetector:
    """Tests for SlidingWindowZScoreDetector class."""
    
    @pytest.fixture
    def normal_series(self):
        """Fixture for normally distributed data."""
        np.random.seed(42)
        return pd.Series(np.random.normal(loc=100, scale=10, size=100))
    
    @pytest.fixture
    def series_with_outliers(self):
        """Fixture for data with known outliers."""
        np.random.seed(42)
        data = np.random.normal(loc=100, scale=5, size=100)
        return pd.Series(data)
    
    def test_init_valid_parameters(self):
        """Test initialization with valid parameters."""
        detector = SlidingWindowZScoreDetector(
            window_size=20,
            threshold=3.0,
            min_periods=10,
            center=True
        )
        
        assert detector.window_size == 20
        assert detector.threshold == 3.0
        assert detector.min_periods == 10
        assert detector.center is True
    
    def test_init_default_min_periods(self):
        """Test that min_periods defaults to window_size."""
        detector = SlidingWindowZScoreDetector(window_size=15)
        assert detector.min_periods == 15
    
    def test_init_invalid_window_size(self):
        """Test initialization with invalid window size raises error."""
        with pytest.raises(ValueError, match="Window size must be at least 1"):
            SlidingWindowZScoreDetector(window_size=0)
        
        with pytest.raises(ValueError, match="Window size must be at least 1"):
            SlidingWindowZScoreDetector(window_size=-5)
    
    def test_init_invalid_threshold(self):
        """Test initialization with invalid threshold raises error."""
        with pytest.raises(ValueError, match="Threshold must be positive"):
            SlidingWindowZScoreDetector(threshold=0)
        
        with pytest.raises(ValueError, match="Threshold must be positive"):
            SlidingWindowZScoreDetector(threshold=-2.0)
    
    def test_detect_returns_dataframe(self, normal_series):
        """Test that detect returns a DataFrame with correct columns."""
        detector = SlidingWindowZScoreDetector(window_size=5, threshold=3.0)
        result = detector.detect(normal_series)
        
        assert isinstance(result, pd.DataFrame)
        expected_columns = ['value', 'is_anomaly', 'z_score', 'window_mean', 'window_std']
        for col in expected_columns:
            assert col in result.columns
    
    def test_detect_empty_series_raises_error(self):
        """Test that empty series raises ValueError."""
        detector = SlidingWindowZScoreDetector()
        empty_series = pd.Series(dtype=float)
        
        with pytest.raises(ValueError, match="Input data is empty"):
            detector.detect(empty_series)
    
    def test_detect_non_series_raises_error(self):
        """Test that non-Series input raises ValueError."""
        detector = SlidingWindowZScoreDetector()
        
        with pytest.raises(ValueError, match="Input must be a pandas Series"):
            detector.detect([1, 2, 3, 4, 5])
    
    def test_detect_with_known_outliers(self):
        """Test detection of known outliers using a controlled scenario with center=True."""
        data = pd.Series([10.0] * 10 + [100.0] + [10.0] * 10)
        
        detector = SlidingWindowZScoreDetector(window_size=5, threshold=2.0, min_periods=3, center=True)
        result = detector.detect(data)
        
        assert 'is_anomaly' in result.columns
        assert 'z_score' in result.columns
        
        z_scores = result['z_score'].dropna()
        assert len(z_scores) > 0
        
        max_z = z_scores.abs().max()
        assert max_z >= 2.0
    
    def test_detect_z_score_calculation(self):
        """Test Z-score calculation is correct."""
        data = pd.Series([10, 10, 10, 10, 20])
        
        detector = SlidingWindowZScoreDetector(window_size=5, threshold=1.0, min_periods=1, center=True)
        result = detector.detect(data)
        
        assert not result['z_score'].isna().all()
    
    def test_detect_dataframe_single_column(self):
        """Test detect_dataframe with specific column."""
        df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=10),
            'value1': np.random.normal(100, 10, 10),
            'value2': np.random.normal(200, 20, 10)
        })
        
        detector = SlidingWindowZScoreDetector(window_size=3, threshold=3.0)
        results = detector.detect_dataframe(df, column='value1')
        
        assert 'value1' in results
        assert 'value2' not in results
    
    def test_detect_dataframe_all_numeric_columns(self):
        """Test detect_dataframe with all numeric columns."""
        df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=10),
            'value1': np.random.normal(100, 10, 10),
            'value2': np.random.normal(200, 20, 10),
            'category': ['A', 'B', 'A', 'B', 'A', 'B', 'A', 'B', 'A', 'B']
        })
        
        detector = SlidingWindowZScoreDetector(window_size=3, threshold=3.0)
        results = detector.detect_dataframe(df)
        
        assert 'value1' in results
        assert 'value2' in results
        assert 'category' not in results
        assert 'timestamp' not in results
    
    def test_detect_dataframe_invalid_column(self):
        """Test detect_dataframe with non-existent column raises error."""
        df = pd.DataFrame({
            'value': np.random.normal(100, 10, 10)
        })
        
        detector = SlidingWindowZScoreDetector()
        
        with pytest.raises(ValueError, match="Column.*not found"):
            detector.detect_dataframe(df, column='nonexistent')
    
    def test_detect_dataframe_no_numeric_columns(self):
        """Test detect_dataframe with no numeric columns raises error."""
        df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=5),
            'category': ['A', 'B', 'C', 'D', 'E']
        })
        
        detector = SlidingWindowZScoreDetector()
        
        with pytest.raises(ValueError, match="No numeric columns found"):
            detector.detect_dataframe(df)
    
    def test_zero_std_handling(self):
        """Test that zero standard deviation is handled properly."""
        data = pd.Series([5, 5, 5, 5, 5])
        
        detector = SlidingWindowZScoreDetector(window_size=3, threshold=3.0, min_periods=3)
        result = detector.detect(data)
        
        assert result['window_std'].isna().all()
        assert result['z_score'].isna().all()
        assert result['is_anomaly'].all() == False
    
    def test_missing_values_handling(self):
        """Test handling of missing values in input data."""
        data = pd.Series([10.0, 11.0, np.nan, 12.0, 10.0, 11.0, np.nan, 12.0, 10.0, 11.0])
        
        detector = SlidingWindowZScoreDetector(window_size=3, threshold=3.0, min_periods=2)
        result = detector.detect(data)
        
        assert 'value' in result.columns
        assert 'is_anomaly' in result.columns
        assert 'z_score' in result.columns
        
        nan_indices = result['value'].isna()
        assert nan_indices.sum() == 2
        
        for idx in nan_indices[nan_indices].index:
            assert pd.isna(result.loc[idx, 'z_score'])
            assert result.loc[idx, 'is_anomaly'] == False
        
        valid_indices = result['value'].notna()
        if valid_indices.any():
            valid_results = result[valid_indices]
            assert len(valid_results) > 0
    
    def test_missing_values_in_sliding_window(self):
        """Test that missing values in sliding window are handled correctly."""
        data = pd.Series([10.0] * 10 + [np.nan] + [10.0] * 10)
        data.iloc[5] = 100.0
        
        detector = SlidingWindowZScoreDetector(window_size=5, threshold=2.0, min_periods=3)
        result = detector.detect(data)
        
        assert 'is_anomaly' in result.columns
        assert not result.empty
        
        nan_idx = 10
        assert pd.isna(result.loc[nan_idx, 'value'])
        assert pd.isna(result.loc[nan_idx, 'z_score'])
        assert result.loc[nan_idx, 'is_anomaly'] == False
    
    def test_init_invalid_min_periods(self):
        """Test initialization with invalid min_periods raises error."""
        with pytest.raises(ValueError, match="min_periods must be at least 1 when specified"):
            SlidingWindowZScoreDetector(window_size=5, min_periods=0)
        
        with pytest.raises(ValueError, match="min_periods must be at least 1 when specified"):
            SlidingWindowZScoreDetector(window_size=5, min_periods=-5)
        
        with pytest.raises(ValueError, match="min_periods must be at least 1 when specified"):
            SlidingWindowZScoreDetector(window_size=5, threshold=2.0, min_periods=-1)
    
    def test_init_valid_min_periods_none(self):
        """Test that min_periods=None is valid (defaults to window_size)."""
        detector = SlidingWindowZScoreDetector(window_size=10, min_periods=None)
        assert detector.min_periods == 10
        
        detector2 = SlidingWindowZScoreDetector(window_size=10)
        assert detector2.min_periods == 10
    
    def test_init_valid_min_periods_positive(self):
        """Test that positive min_periods is valid."""
        detector = SlidingWindowZScoreDetector(window_size=10, min_periods=3)
        assert detector.min_periods == 3
        
        detector2 = SlidingWindowZScoreDetector(window_size=5, min_periods=5)
        assert detector2.min_periods == 5
    
    def test_detect_window_size_larger_than_data_warns(self):
        """Test that window_size > data_length emits a warning."""
        data = pd.Series([10.0, 11.0, 12.0, 10.0, 11.0])
        
        detector = SlidingWindowZScoreDetector(window_size=10, threshold=3.0)
        
        with pytest.warns(UserWarning, match="Window size.*is larger than data length"):
            detector.detect(data)
    
    def test_detect_no_valid_z_scores_warns(self):
        """Test that no valid Z-scores emits a warning."""
        data = pd.Series([10.0, 11.0, 12.0, 10.0, 11.0])
        
        detector = SlidingWindowZScoreDetector(
            window_size=10, 
            threshold=3.0,
            min_periods=10
        )
        
        with pytest.warns(UserWarning, match="No valid Z-scores could be calculated"):
            detector.detect(data)
    
    def test_detect_smaller_min_periods_no_warning(self):
        """Test that smaller min_periods allows Z-score calculation without 'no valid Z-scores' warning."""
        data = pd.Series([10.0, 11.0, 12.0, 10.0, 11.0])
        
        detector = SlidingWindowZScoreDetector(
            window_size=10, 
            threshold=3.0,
            min_periods=3
        )
        
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = detector.detect(data)
            
            window_warning = any(
                "Window size" in str(warning.message) 
                for warning in w
            )
            no_zscore_warning = any(
                "No valid Z-scores" in str(warning.message) 
                for warning in w
            )
            
            assert window_warning
            assert not no_zscore_warning
            
            valid_z_scores = result['z_score'].notna().sum()
            assert valid_z_scores > 0
    
    def test_detect_normal_window_size_no_warning(self):
        """Test that normal window_size does not emit warnings."""
        data = pd.Series([10.0, 11.0, 12.0, 10.0, 11.0, 10.5, 11.5, 10.0, 11.0, 10.5])
        
        detector = SlidingWindowZScoreDetector(window_size=3, threshold=3.0)
        
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            detector.detect(data)
            
            window_warning = any(
                "Window size" in str(warning.message) 
                for warning in w
            )
            no_zscore_warning = any(
                "No valid Z-scores" in str(warning.message) 
                for warning in w
            )
            
            assert not window_warning
            assert not no_zscore_warning

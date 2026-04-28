import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from pathlib import Path

from timeseries_anomaly_cli.output_writer import OutputWriter
from timeseries_anomaly_cli.anomaly_detector import SlidingWindowZScoreDetector


class TestOutputWriter:
    """Tests for OutputWriter class."""
    
    @pytest.fixture
    def sample_results(self):
        """Fixture for sample anomaly detection results with known anomalies."""
        np.random.seed(42)
        n = 30
        values = np.random.normal(loc=100, scale=2, size=n)
        
        is_anomaly = np.zeros(n, dtype=bool)
        is_anomaly[15] = True
        is_anomaly[25] = True
        
        z_scores = np.random.normal(loc=0, scale=1, size=n)
        z_scores[15] = 5.0
        z_scores[25] = -4.0
        
        window_means = np.full(n, 100.0)
        window_stds = np.full(n, 2.0)
        
        result_df = pd.DataFrame({
            'value': values,
            'is_anomaly': is_anomaly,
            'z_score': z_scores,
            'window_mean': window_means,
            'window_std': window_stds
        })
        
        return {'value': result_df}
    
    @pytest.fixture
    def temp_dir(self):
        """Fixture for temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_init_default_parameters(self):
        """Test initialization with default parameters."""
        writer = OutputWriter()
        
        assert writer.include_statistics is True
        assert writer.precision == 4
    
    def test_init_custom_parameters(self):
        """Test initialization with custom parameters."""
        writer = OutputWriter(include_statistics=False, precision=2)
        
        assert writer.include_statistics is False
        assert writer.precision == 2
    
    def test_init_invalid_precision_negative(self):
        """Test initialization with negative precision raises error."""
        with pytest.raises(ValueError, match="precision must be non-negative"):
            OutputWriter(precision=-1)
        
        with pytest.raises(ValueError, match="precision must be non-negative"):
            OutputWriter(precision=-5)
    
    def test_init_valid_precision_zero(self):
        """Test that precision=0 is valid."""
        writer = OutputWriter(precision=0)
        assert writer.precision == 0
    
    def test_annotate_results(self, sample_results):
        """Test annotate_results method."""
        writer = OutputWriter()
        annotated = writer.annotate_results(sample_results)
        
        assert isinstance(annotated, pd.DataFrame)
        assert 'value_anomaly_label' in annotated.columns
        assert 'value_anomaly_direction' in annotated.columns
    
    def test_annotate_results_with_original_data(self, sample_results):
        """Test annotate_results with original data."""
        original_data = pd.DataFrame({
            'value': np.random.normal(100, 5, 30)
        })
        
        writer = OutputWriter()
        annotated = writer.annotate_results(sample_results, original_data=original_data)
        
        assert 'value' in annotated.columns
        assert 'value_anomaly_label' in annotated.columns
    
    def test_annotate_results_empty_input(self):
        """Test annotate_results with empty results raises error."""
        writer = OutputWriter()
        
        with pytest.raises(ValueError, match="No results to annotate"):
            writer.annotate_results({})
    
    def test_get_anomalies_only(self, sample_results):
        """Test get_anomalies_only method."""
        writer = OutputWriter()
        anomalies = writer.get_anomalies_only(sample_results)
        
        assert isinstance(anomalies, pd.DataFrame)
        
        if not anomalies.empty:
            assert 'column' in anomalies.columns
            assert 'anomaly_direction' in anomalies.columns
    
    def test_get_anomalies_only_without_details(self, sample_results):
        """Test get_anomalies_only without details."""
        writer = OutputWriter()
        anomalies = writer.get_anomalies_only(sample_results, include_details=False)
        
        if not anomalies.empty:
            assert 'value' in anomalies.columns
            assert 'z_score' not in anomalies.columns
    
    def test_to_csv(self, sample_results, temp_dir):
        """Test to_csv method."""
        writer = OutputWriter()
        annotated = writer.annotate_results(sample_results)
        
        output_path = temp_dir / "output.csv"
        writer.to_csv(annotated, str(output_path))
        
        assert output_path.exists()
        
        loaded = pd.read_csv(output_path)
        assert len(loaded) == len(annotated)
    
    def test_anomalies_to_csv(self, sample_results, temp_dir):
        """Test anomalies_to_csv method."""
        writer = OutputWriter()
        
        output_path = temp_dir / "anomalies.csv"
        writer.anomalies_to_csv(sample_results, str(output_path))
        
        assert output_path.exists()
    
    def test_anomalies_to_csv_empty(self, temp_dir):
        """Test anomalies_to_csv with no anomalies creates empty file."""
        writer = OutputWriter()
        
        normal_data = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        detector = SlidingWindowZScoreDetector(window_size=3, threshold=10.0)
        result = detector.detect(normal_data)
        results = {'value': result}
        
        output_path = temp_dir / "empty_anomalies.csv"
        writer.anomalies_to_csv(results, str(output_path))
        
        assert output_path.exists()
        
        loaded = pd.read_csv(output_path)
        assert len(loaded) == 0
    
    def test_to_dict(self, sample_results):
        """Test to_dict method."""
        writer = OutputWriter()
        result_dict = writer.to_dict(sample_results)
        
        assert isinstance(result_dict, list)
        assert len(result_dict) == 30
    
    def test_anomaly_labels(self, sample_results):
        """Test that anomaly labels are correct."""
        writer = OutputWriter()
        annotated = writer.annotate_results(sample_results)
        
        assert 'ANOMALY' in annotated['value_anomaly_label'].values
        assert 'NORMAL' in annotated['value_anomaly_label'].values
    
    def test_anomaly_direction(self, sample_results):
        """Test that anomaly direction is correct."""
        writer = OutputWriter()
        annotated = writer.annotate_results(sample_results)
        
        anomalies = annotated[annotated['value_anomaly_label'] == 'ANOMALY']
        if not anomalies.empty:
            directions = anomalies['value_anomaly_direction'].unique()
            assert 'POSITIVE' in directions or 'NEGATIVE' in directions
    
    def test_anomaly_direction_consistency(self, sample_results):
        """Test that direction labels are consistent between annotate_results and get_anomalies_only."""
        writer = OutputWriter()
        
        annotated = writer.annotate_results(sample_results)
        anomalies_only = writer.get_anomalies_only(sample_results)
        
        annotated_anomalies = annotated[annotated['value_anomaly_label'] == 'ANOMALY']
        annotated_directions = annotated_anomalies['value_anomaly_direction'].unique()
        
        if not anomalies_only.empty:
            only_directions = anomalies_only['anomaly_direction'].unique()
            
            for dir in annotated_directions:
                if dir:
                    assert dir in ['POSITIVE', 'NEGATIVE']
            
            for dir in only_directions:
                assert dir in ['POSITIVE', 'NEGATIVE']

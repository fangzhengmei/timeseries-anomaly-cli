import pytest
import pandas as pd
import numpy as np
import json
import tempfile
import os
from pathlib import Path

from timeseries_anomaly_cli.summary_report import (
    SummaryReport,
    ColumnSummary,
    OverallSummary
)
from timeseries_anomaly_cli.anomaly_detector import SlidingWindowZScoreDetector


class TestSummaryReport:
    """Tests for SummaryReport class."""
    
    @pytest.fixture
    def sample_results(self):
        """Fixture for sample anomaly detection results."""
        np.random.seed(42)
        data = np.random.normal(loc=100, scale=5, size=30)
        data[15] = 150
        data[25] = 50
        
        series = pd.Series(data, name='value')
        
        detector = SlidingWindowZScoreDetector(window_size=5, threshold=2.0, min_periods=5)
        result_df = detector.detect(series)
        
        return {'value': result_df}
    
    @pytest.fixture
    def temp_dir(self):
        """Fixture for temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_init_parameters(self):
        """Test initialization parameters."""
        reporter = SummaryReport(window_size=20, threshold=3.0, precision=4)
        
        assert reporter.window_size == 20
        assert reporter.threshold == 3.0
        assert reporter.precision == 4
    
    def test_init_invalid_precision_negative(self):
        """Test initialization with negative precision raises error."""
        with pytest.raises(ValueError, match="precision must be non-negative"):
            SummaryReport(window_size=20, threshold=3.0, precision=-1)
        
        with pytest.raises(ValueError, match="precision must be non-negative"):
            SummaryReport(window_size=20, threshold=3.0, precision=-10)
    
    def test_init_valid_precision_zero(self):
        """Test that precision=0 is valid."""
        reporter = SummaryReport(window_size=20, threshold=3.0, precision=0)
        assert reporter.precision == 0
    
    def test_generate_column_summary(self, sample_results):
        """Test generate_column_summary method."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        for col_name, result_df in sample_results.items():
            summary = reporter.generate_column_summary(col_name, result_df)
            
            assert isinstance(summary, ColumnSummary)
            assert summary.column_name == col_name
            assert summary.total_points == len(result_df)
            assert summary.analyzed_points > 0
            assert summary.anomaly_count >= 0
            assert 0 <= summary.anomaly_percentage <= 100
    
    def test_generate_overall_summary(self, sample_results):
        """Test generate_overall_summary method."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        column_summaries = [
            reporter.generate_column_summary(col, df)
            for col, df in sample_results.items()
        ]
        
        overall = reporter.generate_overall_summary(sample_results, column_summaries)
        
        assert isinstance(overall, OverallSummary)
        assert overall.total_columns == len(sample_results)
        assert overall.total_points == sum(s.total_points for s in column_summaries)
        assert overall.window_size == 5
        assert overall.threshold == 2.0
    
    def test_generate_text_report(self, sample_results):
        """Test generate_report with text format."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        report = reporter.generate_report(sample_results, format='text')
        
        assert isinstance(report, str)
        assert 'TIME SERIES ANOMALY DETECTION SUMMARY REPORT' in report
        assert 'OVERVIEW' in report
        assert 'ANOMALY STATISTICS' in report
        assert 'VALUE STATISTICS' in report
        assert 'Z-SCORE STATISTICS' in report
    
    def test_generate_json_report(self, sample_results):
        """Test generate_report with json format."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        report = reporter.generate_report(sample_results, format='json')
        
        assert isinstance(report, str)
        
        report_dict = json.loads(report)
        assert 'overall_summary' in report_dict
        assert 'column_summaries' in report_dict
        
        overall = report_dict['overall_summary']
        assert 'total_columns' in overall
        assert 'total_anomalies' in overall
        assert 'window_size' in overall
        assert 'threshold' in overall
    
    def test_save_report_text(self, sample_results, temp_dir):
        """Test save_report with text format."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        output_path = temp_dir / "report.txt"
        reporter.save_report(sample_results, str(output_path), format='text')
        
        assert output_path.exists()
        
        with open(output_path, 'r') as f:
            content = f.read()
        
        assert 'TIME SERIES ANOMALY DETECTION SUMMARY REPORT' in content
    
    def test_save_report_json(self, sample_results, temp_dir):
        """Test save_report with json format."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        output_path = temp_dir / "report.json"
        reporter.save_report(sample_results, str(output_path), format='json')
        
        assert output_path.exists()
        
        with open(output_path, 'r') as f:
            content = json.load(f)
        
        assert 'overall_summary' in content
        assert 'column_summaries' in content
    
    def test_column_summary_statistics(self, sample_results):
        """Test that column summary contains all expected statistics."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        for col_name, result_df in sample_results.items():
            summary = reporter.generate_column_summary(col_name, result_df)
            
            assert hasattr(summary, 'column_name')
            assert hasattr(summary, 'total_points')
            assert hasattr(summary, 'analyzed_points')
            assert hasattr(summary, 'anomaly_count')
            assert hasattr(summary, 'anomaly_percentage')
            assert hasattr(summary, 'positive_anomalies')
            assert hasattr(summary, 'negative_anomalies')
            assert hasattr(summary, 'min_value')
            assert hasattr(summary, 'max_value')
            assert hasattr(summary, 'mean_value')
            assert hasattr(summary, 'std_value')
            assert hasattr(summary, 'max_z_score')
            assert hasattr(summary, 'min_z_score')
            assert hasattr(summary, 'mean_z_score')
    
    def test_overall_summary_statistics(self, sample_results):
        """Test that overall summary contains all expected statistics."""
        reporter = SummaryReport(window_size=5, threshold=2.0)
        
        column_summaries = [
            reporter.generate_column_summary(col, df)
            for col, df in sample_results.items()
        ]
        
        overall = reporter.generate_overall_summary(sample_results, column_summaries)
        
        assert hasattr(overall, 'total_columns')
        assert hasattr(overall, 'total_points')
        assert hasattr(overall, 'total_anomalies')
        assert hasattr(overall, 'overall_anomaly_percentage')
        assert hasattr(overall, 'columns_with_anomalies')
        assert hasattr(overall, 'analysis_timestamp')
        assert hasattr(overall, 'window_size')
        assert hasattr(overall, 'threshold')
    
    def test_precision_affects_output(self, sample_results):
        """Test that precision parameter affects output."""
        reporter_low = SummaryReport(window_size=5, threshold=2.0, precision=2)
        reporter_high = SummaryReport(window_size=5, threshold=2.0, precision=6)
        
        report_low = reporter_low.generate_report(sample_results, format='text')
        report_high = reporter_high.generate_report(sample_results, format='text')
        
        assert report_low != report_high
    
    def test_multiple_columns(self):
        """Test summary report with multiple columns."""
        np.random.seed(42)
        detector = SlidingWindowZScoreDetector(window_size=5, threshold=2.0, min_periods=5)
        
        series1 = pd.Series(np.random.normal(100, 5, 30), name='col1')
        series2 = pd.Series(np.random.normal(200, 10, 30), name='col2')
        
        results = {
            'col1': detector.detect(series1),
            'col2': detector.detect(series2)
        }
        
        reporter = SummaryReport(window_size=5, threshold=2.0)
        report = reporter.generate_report(results, format='text')
        
        assert 'col1' in report
        assert 'col2' in report

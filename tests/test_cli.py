import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from pathlib import Path
from click.testing import CliRunner

from timeseries_anomaly_cli.cli import main, detect, info


class TestCLI:
    """Tests for CLI commands."""
    
    @pytest.fixture
    def runner(self):
        """Fixture for Click CLI runner."""
        return CliRunner()
    
    @pytest.fixture
    def sample_csv_path(self):
        """Fixture for sample CSV file path."""
        return Path(__file__).parent / "test_data" / "sample_timeseries.csv"
    
    @pytest.fixture
    def temp_dir(self):
        """Fixture for temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_main_group_help(self, runner):
        """Test main group help command."""
        result = runner.invoke(main, ['--help'])
        
        assert result.exit_code == 0
        assert 'Time Series Anomaly Detection CLI' in result.output
        assert 'detect' in result.output
        assert 'info' in result.output
    
    def test_version_command(self, runner):
        """Test version command."""
        result = runner.invoke(main, ['--version'])
        
        assert result.exit_code == 0
        assert '0.1.0' in result.output
    
    def test_info_command(self, runner, sample_csv_path):
        """Test info command."""
        result = runner.invoke(info, [str(sample_csv_path)])
        
        assert result.exit_code == 0
        assert 'DATA FILE INFORMATION' in result.output
        assert 'Total Rows' in result.output
        assert 'Total Columns' in result.output
    
    def test_info_command_with_specific_columns(self, runner, sample_csv_path):
        """Test info command with specific column options."""
        result = runner.invoke(info, [
            str(sample_csv_path),
            '--timestamp-col', 'timestamp',
            '--value-col', 'value'
        ])
        
        assert result.exit_code == 0
    
    def test_detect_command_basic(self, runner, sample_csv_path):
        """Test detect command with basic options."""
        result = runner.invoke(detect, [str(sample_csv_path)])
        
        assert result.exit_code == 0
        assert 'Anomaly detection complete' in result.output
    
    def test_detect_command_with_options(self, runner, sample_csv_path):
        """Test detect command with various options."""
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--window-size', '10',
            '--threshold', '2.5',
            '--timestamp-col', 'timestamp',
            '--value-col', 'value',
            '--verbose'
        ])
        
        assert result.exit_code == 0
        assert 'window_size=10' in result.output
        assert 'threshold=2.5' in result.output
    
    def test_detect_command_with_output(self, runner, sample_csv_path, temp_dir):
        """Test detect command with output files."""
        output_path = temp_dir / "output.csv"
        anomalies_path = temp_dir / "anomalies.csv"
        report_path = temp_dir / "report.txt"
        
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--output', str(output_path),
            '--anomalies-only', str(anomalies_path),
            '--report', str(report_path)
        ])
        
        assert result.exit_code == 0
        assert output_path.exists()
        assert anomalies_path.exists()
        assert report_path.exists()
    
    def test_detect_command_with_json_report(self, runner, sample_csv_path, temp_dir):
        """Test detect command with JSON report format."""
        report_path = temp_dir / "report.json"
        
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--report', str(report_path),
            '--report-format', 'json'
        ])
        
        assert result.exit_code == 0
        assert report_path.exists()
        
        import json
        with open(report_path, 'r') as f:
            content = json.load(f)
        
        assert 'overall_summary' in content
        assert 'column_summaries' in content
    
    def test_detect_command_file_not_found(self, runner):
        """Test detect command with non-existent file (click parameter validation)."""
        result = runner.invoke(detect, ['non_existent_file_12345.csv'])
        
        assert result.exit_code == 2
    
    def test_detect_command_center_option(self, runner, sample_csv_path):
        """Test detect command with center option."""
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--window-size', '5',
            '--center',
            '--verbose'
        ])
        
        assert result.exit_code == 0
    
    def test_detect_command_precision_option(self, runner, sample_csv_path, temp_dir):
        """Test detect command with precision option."""
        output_path = temp_dir / "output.csv"
        
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--output', str(output_path),
            '--precision', '2'
        ])
        
        assert result.exit_code == 0
        assert output_path.exists()
    
    def test_detect_command_precision_zero(self, runner, sample_csv_path):
        """Test detect command with precision=0 is valid."""
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--precision', '0'
        ])
        
        assert result.exit_code == 0
    
    def test_detect_command_precision_negative(self, runner, sample_csv_path):
        """Test detect command with negative precision (click parameter validation)."""
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--precision', '-1'
        ])
        
        assert result.exit_code == 2
    
    def test_detect_command_min_periods(self, runner, sample_csv_path):
        """Test detect command with min-periods option."""
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--window-size', '10',
            '--min-periods', '5'
        ])
        
        assert result.exit_code == 0
    
    def test_info_command_file_not_found(self, runner):
        """Test info command with non-existent file (click parameter validation)."""
        result = runner.invoke(info, ['non_existent_file_12345.csv'])
        
        assert result.exit_code == 2
    
    def test_detect_command_help(self, runner):
        """Test detect command help."""
        result = runner.invoke(detect, ['--help'])
        
        assert result.exit_code == 0
        assert 'Detect anomalies in time series data' in result.output
        assert 'window-size' in result.output
        assert 'threshold' in result.output
        assert 'output' in result.output
    
    def test_info_command_help(self, runner):
        """Test info command help."""
        result = runner.invoke(info, ['--help'])
        
        assert result.exit_code == 0
        assert 'Display information about the input data file' in result.output
    
    def test_detect_command_invalid_value_col(self, runner, sample_csv_path):
        """Test detect command with invalid value column (tests our error handling)."""
        result = runner.invoke(detect, [
            str(sample_csv_path),
            '--value-col', 'non_existent_column'
        ])
        
        assert result.exit_code == 1
        assert 'Error' in result.output
    
    def test_info_command_invalid_timestamp_col(self, runner, sample_csv_path):
        """Test info command with invalid timestamp column (tests our error handling)."""
        result = runner.invoke(info, [
            str(sample_csv_path),
            '--timestamp-col', 'non_existent_column'
        ])
        
        assert result.exit_code == 1
        assert 'Error' in result.output

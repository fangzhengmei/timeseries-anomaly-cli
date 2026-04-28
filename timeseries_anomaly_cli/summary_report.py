import pandas as pd
import numpy as np
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class ColumnSummary:
    """Summary statistics for a single column."""
    column_name: str
    total_points: int
    analyzed_points: int
    anomaly_count: int
    anomaly_percentage: float
    positive_anomalies: int
    negative_anomalies: int
    min_value: float
    max_value: float
    mean_value: float
    std_value: float
    max_z_score: float
    min_z_score: float
    mean_z_score: float


@dataclass
class OverallSummary:
    """Overall summary statistics for all columns."""
    total_columns: int
    total_points: int
    total_anomalies: int
    overall_anomaly_percentage: float
    columns_with_anomalies: int
    analysis_timestamp: str
    window_size: int
    threshold: float


class SummaryReport:
    """Generator for anomaly detection summary reports."""
    
    def __init__(
        self,
        window_size: int,
        threshold: float,
        precision: int = 4,
    ):
        """
        Initialize the summary report generator.
        
        Args:
            window_size: Window size used for anomaly detection.
            threshold: Z-score threshold used for anomaly detection.
            precision: Number of decimal places for floating point numbers.
        """
        if precision < 0:
            raise ValueError("precision must be non-negative")
        
        self.window_size = window_size
        self.threshold = threshold
        self.precision = precision
    
    def generate_column_summary(
        self,
        column_name: str,
        result_df: pd.DataFrame,
    ) -> ColumnSummary:
        """
        Generate summary statistics for a single column.
        
        Args:
            column_name: Name of the column.
            result_df: Anomaly detection results for the column.
            
        Returns:
            ColumnSummary object with statistics.
        """
        total_points = len(result_df)
        analyzed_points = result_df['z_score'].notna().sum()
        
        anomalies = result_df[result_df['is_anomaly']]
        anomaly_count = len(anomalies)
        anomaly_percentage = (anomaly_count / analyzed_points * 100) if analyzed_points > 0 else 0.0
        
        positive_anomalies = (anomalies['z_score'] > 0).sum()
        negative_anomalies = (anomalies['z_score'] < 0).sum()
        
        values = result_df['value'].dropna()
        z_scores = result_df['z_score'].dropna()
        
        return ColumnSummary(
            column_name=column_name,
            total_points=total_points,
            analyzed_points=analyzed_points,
            anomaly_count=anomaly_count,
            anomaly_percentage=round(anomaly_percentage, self.precision),
            positive_anomalies=positive_anomalies,
            negative_anomalies=negative_anomalies,
            min_value=round(values.min(), self.precision) if len(values) > 0 else 0.0,
            max_value=round(values.max(), self.precision) if len(values) > 0 else 0.0,
            mean_value=round(values.mean(), self.precision) if len(values) > 0 else 0.0,
            std_value=round(values.std(), self.precision) if len(values) > 0 else 0.0,
            max_z_score=round(z_scores.max(), self.precision) if len(z_scores) > 0 else 0.0,
            min_z_score=round(z_scores.min(), self.precision) if len(z_scores) > 0 else 0.0,
            mean_z_score=round(z_scores.mean(), self.precision) if len(z_scores) > 0 else 0.0,
        )
    
    def generate_overall_summary(
        self,
        results: Dict[str, pd.DataFrame],
        column_summaries: List[ColumnSummary],
    ) -> OverallSummary:
        """
        Generate overall summary statistics.
        
        Args:
            results: Dictionary of anomaly detection results per column.
            column_summaries: List of column summaries.
            
        Returns:
            OverallSummary object with statistics.
        """
        total_columns = len(results)
        total_points = sum(s.total_points for s in column_summaries)
        total_anomalies = sum(s.anomaly_count for s in column_summaries)
        total_analyzed = sum(s.analyzed_points for s in column_summaries)
        
        overall_anomaly_percentage = (
            (total_anomalies / total_analyzed * 100) 
            if total_analyzed > 0 else 0.0
        )
        
        columns_with_anomalies = sum(1 for s in column_summaries if s.anomaly_count > 0)
        
        return OverallSummary(
            total_columns=total_columns,
            total_points=total_points,
            total_anomalies=total_anomalies,
            overall_anomaly_percentage=round(overall_anomaly_percentage, self.precision),
            columns_with_anomalies=columns_with_anomalies,
            analysis_timestamp=datetime.now().isoformat(),
            window_size=self.window_size,
            threshold=self.threshold,
        )
    
    def generate_report(
        self,
        results: Dict[str, pd.DataFrame],
        format: str = 'text',
    ) -> str:
        """
        Generate a formatted summary report.
        
        Args:
            results: Dictionary of anomaly detection results per column.
            format: Output format ('text' or 'json').
            
        Returns:
            Formatted report string.
        """
        column_summaries = [
            self.generate_column_summary(col, df)
            for col, df in results.items()
        ]
        
        overall = self.generate_overall_summary(results, column_summaries)
        
        if format.lower() == 'json':
            return self._generate_json_report(overall, column_summaries)
        else:
            return self._generate_text_report(overall, column_summaries)
    
    def _generate_text_report(
        self,
        overall: OverallSummary,
        column_summaries: List[ColumnSummary],
    ) -> str:
        """Generate a human-readable text report."""
        lines = []
        lines.append("=" * 60)
        lines.append("TIME SERIES ANOMALY DETECTION SUMMARY REPORT")
        lines.append("=" * 60)
        lines.append("")
        
        lines.append("--- OVERVIEW ---")
        lines.append(f"Analysis Timestamp: {overall.analysis_timestamp}")
        lines.append(f"Window Size: {overall.window_size}")
        lines.append(f"Z-Score Threshold: {overall.threshold}")
        lines.append("")
        lines.append(f"Total Columns Analyzed: {overall.total_columns}")
        lines.append(f"Total Data Points: {overall.total_points}")
        lines.append(f"Total Anomalies Detected: {overall.total_anomalies}")
        lines.append(f"Overall Anomaly Percentage: {overall.overall_anomaly_percentage}%")
        lines.append(f"Columns with Anomalies: {overall.columns_with_anomalies}/{overall.total_columns}")
        lines.append("")
        
        for summary in column_summaries:
            lines.append("-" * 60)
            lines.append(f"--- COLUMN: {summary.column_name}")
            lines.append("-" * 60)
            lines.append(f"Total Points: {summary.total_points}")
            lines.append(f"Analyzed Points: {summary.analyzed_points}")
            lines.append("")
            lines.append("--- ANOMALY STATISTICS ---")
            lines.append(f"Anomaly Count: {summary.anomaly_count}")
            lines.append(f"Anomaly Percentage: {summary.anomaly_percentage}%")
            lines.append(f"Positive Anomalies (High Outliers): {summary.positive_anomalies}")
            lines.append(f"Negative Anomalies (Low Outliers): {summary.negative_anomalies}")
            lines.append("")
            lines.append("--- VALUE STATISTICS ---")
            lines.append(f"Min Value: {summary.min_value}")
            lines.append(f"Max Value: {summary.max_value}")
            lines.append(f"Mean Value: {summary.mean_value}")
            lines.append(f"Std Deviation: {summary.std_value}")
            lines.append("")
            lines.append("--- Z-SCORE STATISTICS ---")
            lines.append(f"Max Z-Score: {summary.max_z_score}")
            lines.append(f"Min Z-Score: {summary.min_z_score}")
            lines.append(f"Mean Z-Score: {summary.mean_z_score}")
            lines.append("")
        
        lines.append("=" * 60)
        lines.append("END OF REPORT")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def _generate_json_report(
        self,
        overall: OverallSummary,
        column_summaries: List[ColumnSummary],
    ) -> str:
        """Generate a JSON formatted report."""
        import json
        
        report_dict = {
            "overall_summary": asdict(overall),
            "column_summaries": [asdict(s) for s in column_summaries]
        }
        
        return json.dumps(report_dict, indent=2, default=str)
    
    def save_report(
        self,
        results: Dict[str, pd.DataFrame],
        filepath: str,
        format: str = 'text',
    ) -> None:
        """
        Save the summary report to a file.
        
        Args:
            results: Dictionary of anomaly detection results per column.
            filepath: Output file path.
            format: Output format ('text' or 'json').
        """
        from pathlib import Path
        
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = self.generate_report(results, format=format)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)

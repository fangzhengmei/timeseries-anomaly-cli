import click
import sys
from pathlib import Path
from typing import Optional

from .data_loader import DataLoader
from .anomaly_detector import SlidingWindowZScoreDetector
from .output_writer import OutputWriter
from .summary_report import SummaryReport


@click.group()
@click.version_option(version='0.1.0')
def main():
    """Time Series Anomaly Detection CLI using sliding window Z-score method."""
    pass


@main.command()
@click.argument('input_file', type=click.Path(exists=True, dir_okay=False))
@click.option('--timestamp-col', '-t', default=None,
              help='Name of the timestamp column. Auto-detected if not specified.')
@click.option('--value-col', '-v', default=None,
              help='Name of the value column. Uses all numeric columns if not specified.')
@click.option('--timestamp-format', '-f', default=None,
              help='Format string for parsing timestamps (e.g., "%Y-%m-%d %H:%M:%S").')
@click.option('--window-size', '-w', default=20, type=int,
              help='Size of the sliding window for Z-score calculation. Default: 20')
@click.option('--threshold', '-z', default=3.0, type=float,
              help='Z-score threshold for anomaly detection. Default: 3.0')
@click.option('--min-periods', '-p', default=None, type=int,
              help='Minimum observations required in window. Defaults to window size.')
@click.option('--center/--no-center', default=False,
              help='Center the window around current point. Default: False')
@click.option('--output', '-o', default=None, type=click.Path(),
              help='Output file path for annotated results (CSV).')
@click.option('--anomalies-only', '-a', default=None, type=click.Path(),
              help='Output file path for anomalies only (CSV).')
@click.option('--report', '-r', default=None, type=click.Path(),
              help='Output file path for summary report.')
@click.option('--report-format', default='text', type=click.Choice(['text', 'json']),
              help='Format of the summary report. Default: text')
@click.option('--precision', default=4, type=click.IntRange(min=0),
              help='Decimal precision for output. Default: 4')
@click.option('--verbose', '-V', is_flag=True,
              help='Print detailed information to console.')
def detect(
    input_file: str,
    timestamp_col: Optional[str],
    value_col: Optional[str],
    timestamp_format: Optional[str],
    window_size: int,
    threshold: float,
    min_periods: Optional[int],
    center: bool,
    output: Optional[str],
    anomalies_only: Optional[str],
    report: Optional[str],
    report_format: str,
    precision: int,
    verbose: bool,
):
    """
    Detect anomalies in time series data using sliding window Z-score method.
    
    INPUT_FILE: Path to the CSV file containing time series data.
    """
    try:
        if verbose:
            click.echo(f"Loading data from: {input_file}")
        
        loader = DataLoader(
            timestamp_col=timestamp_col,
            value_col=value_col,
            timestamp_format=timestamp_format,
        )
        df = loader.load(input_file)
        
        if verbose:
            click.echo(f"Loaded {len(df)} rows, {len(df.columns)} columns")
            click.echo(f"Columns: {', '.join(df.columns)}")
        
        detector = SlidingWindowZScoreDetector(
            window_size=window_size,
            threshold=threshold,
            min_periods=min_periods,
            center=center,
        )
        
        if verbose:
            click.echo(f"Running anomaly detection with window_size={window_size}, threshold={threshold}")
        
        results = detector.detect_dataframe(df)
        
        total_anomalies = sum(
            result_df['is_anomaly'].sum()
            for result_df in results.values()
        )
        
        click.echo(f"Anomaly detection complete. Total anomalies detected: {total_anomalies}")
        
        writer = OutputWriter(
            include_statistics=True,
            precision=precision,
        )
        
        if output:
            annotated = writer.annotate_results(results, original_data=df)
            writer.to_csv(annotated, output)
            click.echo(f"Annotated results saved to: {output}")
        
        if anomalies_only:
            writer.anomalies_to_csv(results, anomalies_only)
            click.echo(f"Anomalies-only results saved to: {anomalies_only}")
        
        reporter = SummaryReport(
            window_size=window_size,
            threshold=threshold,
            precision=precision,
        )
        
        if report:
            reporter.save_report(results, report, format=report_format)
            click.echo(f"Summary report saved to: {report}")
        
        if verbose or not (output or anomalies_only or report):
            summary = reporter.generate_report(results, format='text')
            click.echo("\n" + summary)
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@main.command()
@click.argument('input_file', type=click.Path(exists=True, dir_okay=False))
@click.option('--timestamp-col', '-t', default=None,
              help='Name of the timestamp column. Auto-detected if not specified.')
@click.option('--value-col', '-v', default=None,
              help='Name of the value column. Uses all numeric columns if not specified.')
def info(input_file: str, timestamp_col: Optional[str], value_col: Optional[str]):
    """Display information about the input data file."""
    try:
        loader = DataLoader(
            timestamp_col=timestamp_col,
            value_col=value_col,
        )
        df = loader.load(input_file)
        
        click.echo("=" * 50)
        click.echo("DATA FILE INFORMATION")
        click.echo("=" * 50)
        click.echo(f"File: {input_file}")
        click.echo(f"Total Rows: {len(df)}")
        click.echo(f"Total Columns: {len(df.columns)}")
        click.echo("")
        click.echo("Columns:")
        for col in df.columns:
            dtype = df[col].dtype
            click.echo(f"  - {col}: {dtype}")
        click.echo("")
        click.echo("Summary Statistics:")
        click.echo(df.describe().to_string())
        click.echo("=" * 50)
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()

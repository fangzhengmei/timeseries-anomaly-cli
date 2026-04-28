import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class AnomalyResult:
    """Data class to hold anomaly detection results."""
    is_anomaly: bool
    z_score: float
    window_mean: float
    window_std: float
    value: float


class SlidingWindowZScoreDetector:
    """
    Anomaly detection using sliding window Z-score method.
    
    The Z-score is calculated as: (value - mean) / std
    where mean and std are calculated over a sliding window of historical data.
    """
    
    def __init__(
        self,
        window_size: int = 20,
        threshold: float = 3.0,
        min_periods: Optional[int] = None,
        center: bool = False,
    ):
        """
        Initialize the sliding window Z-score detector.
        
        Args:
            window_size: Size of the sliding window for calculating mean and std.
            threshold: Z-score threshold for anomaly detection. Values with absolute
                      Z-score greater than this threshold are considered anomalies.
            min_periods: Minimum number of observations in window required to have
                        a valid value. If None, defaults to window_size.
            center: If True, the window is centered around the current point.
                   If False, the window includes only previous points.
        """
        if window_size < 1:
            raise ValueError("Window size must be at least 1")
        if threshold <= 0:
            raise ValueError("Threshold must be positive")
        
        self.window_size = window_size
        self.threshold = threshold
        self.min_periods = min_periods if min_periods is not None else window_size
        self.center = center
    
    def detect(self, data: pd.Series) -> pd.DataFrame:
        """
        Detect anomalies in the time series data.
        
        Args:
            data: Time series data as a pandas Series.
            
        Returns:
            DataFrame with columns:
            - value: Original value
            - is_anomaly: Boolean indicating if the point is an anomaly
            - z_score: Calculated Z-score
            - window_mean: Mean of the sliding window
            - window_std: Standard deviation of the sliding window
        """
        if not isinstance(data, pd.Series):
            raise ValueError("Input must be a pandas Series")
        
        if data.empty:
            raise ValueError("Input data is empty")
        
        data = data.copy()
        
        rolling = data.rolling(
            window=self.window_size,
            min_periods=self.min_periods,
            center=self.center
        )
        
        window_mean = rolling.mean()
        window_std = rolling.std(ddof=0)
        
        window_std = window_std.replace(0, np.nan)
        
        z_score = (data - window_mean) / window_std
        
        is_anomaly = (z_score.abs() > self.threshold) & (~z_score.isna())
        
        result = pd.DataFrame({
            'value': data,
            'is_anomaly': is_anomaly,
            'z_score': z_score,
            'window_mean': window_mean,
            'window_std': window_std
        }, index=data.index)
        
        return result
    
    def detect_dataframe(
        self, 
        df: pd.DataFrame, 
        column: Optional[str] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Detect anomalies in all numeric columns of a DataFrame.
        
        Args:
            df: Input DataFrame with time series data.
            column: Specific column to analyze. If None, analyze all numeric columns.
            
        Returns:
            Dictionary mapping column names to their anomaly detection results.
        """
        results = {}
        
        if column:
            if column not in df.columns:
                raise ValueError(f"Column '{column}' not found in DataFrame")
            columns_to_analyze = [column]
        else:
            columns_to_analyze = [
                col for col in df.columns 
                if pd.api.types.is_numeric_dtype(df[col])
            ]
        
        if not columns_to_analyze:
            raise ValueError("No numeric columns found in DataFrame")
        
        for col in columns_to_analyze:
            results[col] = self.detect(df[col])
        
        return results

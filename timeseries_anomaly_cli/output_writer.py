import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from pathlib import Path


class OutputWriter:
    """Writer for anomaly detection results with annotation."""
    
    ANOMALY_MARKER = 'ANOMALY'
    NORMAL_MARKER = 'NORMAL'
    
    def __init__(
        self,
        include_statistics: bool = True,
        precision: int = 4,
    ):
        """
        Initialize the output writer.
        
        Args:
            include_statistics: Whether to include window statistics in output.
            precision: Number of decimal places for floating point numbers.
        """
        if precision < 0:
            raise ValueError("precision must be non-negative")
        
        self.include_statistics = include_statistics
        self.precision = precision
    
    def annotate_results(
        self,
        results: Dict[str, pd.DataFrame],
        original_data: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Annotate anomaly detection results with readable labels.
        
        Args:
            results: Dictionary of anomaly detection results per column.
            original_data: Original input data (optional, for merging).
            
        Returns:
            DataFrame with annotated results.
        """
        if not results:
            raise ValueError("No results to annotate")
        
        dfs = []
        
        for col_name, result_df in results.items():
            annotated = result_df.copy()
            
            annotated['anomaly_label'] = np.where(
                annotated['is_anomaly'],
                self.ANOMALY_MARKER,
                self.NORMAL_MARKER
            )
            
            annotated['anomaly_direction'] = np.where(
                annotated['is_anomaly'],
                np.where(
                    annotated['z_score'] > 0,
                    'POSITIVE',
                    'NEGATIVE'
                ),
                ''
            )
            
            annotated = annotated.round(self.precision)
            
            annotated = annotated.add_prefix(f'{col_name}_')
            
            dfs.append(annotated)
        
        result = pd.concat(dfs, axis=1)
        
        if original_data is not None:
            result = pd.concat([original_data, result], axis=1)
        
        return result
    
    def get_anomalies_only(
        self,
        results: Dict[str, pd.DataFrame],
        include_details: bool = True,
    ) -> pd.DataFrame:
        """
        Extract only the anomaly points from results.
        
        Args:
            results: Dictionary of anomaly detection results per column.
            include_details: Whether to include Z-score and statistics.
            
        Returns:
            DataFrame containing only anomaly points.
        """
        anomaly_records = []
        
        for col_name, result_df in results.items():
            anomalies = result_df[result_df['is_anomaly']].copy()
            
            if anomalies.empty:
                continue
            
            anomalies['column'] = col_name
            anomalies['anomaly_direction'] = np.where(
                anomalies['z_score'] > 0,
                'POSITIVE',
                'NEGATIVE'
            )
            
            if not include_details:
                anomalies = anomalies[['column', 'value', 'anomaly_direction']]
            
            anomaly_records.append(anomalies)
        
        if not anomaly_records:
            return pd.DataFrame()
        
        result = pd.concat(anomaly_records, axis=0)
        result = result.round(self.precision)
        
        return result
    
    def to_csv(
        self,
        annotated_results: pd.DataFrame,
        filepath: str,
        index: bool = True,
    ) -> None:
        """
        Save annotated results to CSV file.
        
        Args:
            annotated_results: DataFrame with annotated results.
            filepath: Output file path.
            index: Whether to include index in output.
        """
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        annotated_results.to_csv(filepath, index=index, float_format=f'%.{self.precision}f')
    
    def anomalies_to_csv(
        self,
        results: Dict[str, pd.DataFrame],
        filepath: str,
        include_details: bool = True,
    ) -> None:
        """
        Save only anomaly points to CSV file.
        
        Args:
            results: Dictionary of anomaly detection results per column.
            filepath: Output file path.
            include_details: Whether to include Z-score and statistics.
        """
        anomalies = self.get_anomalies_only(results, include_details)
        
        if anomalies.empty:
            empty_df = pd.DataFrame(columns=['column', 'value', 'anomaly_direction'])
            empty_df.to_csv(filepath, index=False)
            return
        
        self.to_csv(anomalies, filepath, index=True)
    
    def to_dict(
        self,
        results: Dict[str, pd.DataFrame],
        orient: str = 'records',
    ) -> Dict:
        """
        Convert results to dictionary format.
        
        Args:
            results: Dictionary of anomaly detection results per column.
            orient: Orientation of the output dictionary.
            
        Returns:
            Dictionary representation of results.
        """
        annotated = self.annotate_results(results)
        return annotated.to_dict(orient=orient)

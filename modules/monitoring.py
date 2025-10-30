"""
Model monitoring module for loan default prediction.

This module provides monitoring capabilities including data drift detection,
model performance tracking, and Prometheus metrics export.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
import json
import os
from datetime import datetime, timedelta
from scipy import stats
import joblib

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelMonitor:
    """
    Comprehensive model monitoring class for production ML systems.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the ModelMonitor.
        
        Args:
            config: Configuration dictionary for monitoring parameters
        """
        self.config = config or {}
        self.reference_data = None
        self.performance_history = []
        self.drift_reports = []
        self.alert_thresholds = {
            'data_drift': 0.05,  # p-value threshold
            'performance_drop': 0.05,  # relative performance drop
            'prediction_drift': 0.1   # prediction distribution change
        }
        self.alert_thresholds.update(self.config.get('alert_thresholds', {}))
    
    def set_reference_data(self, X_reference: pd.DataFrame, y_reference: pd.Series = None) -> None:
        """
        Set reference data for drift detection.
        
        Args:
            X_reference: Reference feature data
            y_reference: Reference target data (optional)
        """
        self.reference_data = {
            'features': X_reference.copy(),
            'target': y_reference.copy() if y_reference is not None else None,
            'feature_stats': self._calculate_feature_statistics(X_reference),
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Reference data set with {len(X_reference)} samples and {len(X_reference.columns)} features")
    
    def _calculate_feature_statistics(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Calculate statistical properties of features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary of feature statistics
        """
        stats_dict = {}
        
        for column in df.columns:
            if df[column].dtype in ['int64', 'float64']:
                stats_dict[column] = {
                    'mean': float(df[column].mean()),
                    'std': float(df[column].std()),
                    'min': float(df[column].min()),
                    'max': float(df[column].max()),
                    'median': float(df[column].median()),
                    'q25': float(df[column].quantile(0.25)),
                    'q75': float(df[column].quantile(0.75)),
                    'skewness': float(df[column].skew()),
                    'kurtosis': float(df[column].kurtosis())
                }
            else:
                value_counts = df[column].value_counts()
                stats_dict[column] = {
                    'unique_values': int(df[column].nunique()),
                    'mode': str(df[column].mode().iloc[0]) if not df[column].mode().empty else None,
                    'value_distribution': value_counts.to_dict()
                }
        
        return stats_dict
    
    def detect_data_drift(self, X_new: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect data drift using statistical tests.
        
        Args:
            X_new: New data to compare against reference
            
        Returns:
            Dictionary containing drift detection results
        """
        if self.reference_data is None:
            raise ValueError("Reference data must be set before detecting drift")
        
        drift_results = {
            'timestamp': datetime.now().isoformat(),
            'sample_size': len(X_new),
            'feature_drift': {},
            'overall_drift_detected': False,
            'drift_score': 0.0
        }
        
        X_reference = self.reference_data['features']
        
        # Ensure same columns
        common_columns = set(X_reference.columns) & set(X_new.columns)
        if len(common_columns) != len(X_reference.columns):
            logger.warning(f"Column mismatch: {len(common_columns)}/{len(X_reference.columns)} columns match")
        
        drift_detected_count = 0
        
        for column in common_columns:
            if X_reference[column].dtype in ['int64', 'float64']:
                # Kolmogorov-Smirnov test for continuous variables
                ks_statistic, p_value = stats.ks_2samp(X_reference[column], X_new[column])
                
                drift_results['feature_drift'][column] = {
                    'test': 'kolmogorov_smirnov',
                    'statistic': float(ks_statistic),
                    'p_value': float(p_value),
                    'drift_detected': p_value < self.alert_thresholds['data_drift'],
                    'severity': self._calculate_drift_severity(p_value)
                }
                
                if p_value < self.alert_thresholds['data_drift']:
                    drift_detected_count += 1
                    
            else:
                # Chi-square test for categorical variables
                ref_counts = X_reference[column].value_counts()
                new_counts = X_new[column].value_counts()
                
                # Align categories
                all_categories = set(ref_counts.index) | set(new_counts.index)
                ref_aligned = [ref_counts.get(cat, 0) for cat in all_categories]
                new_aligned = [new_counts.get(cat, 0) for cat in all_categories]
                
                if sum(ref_aligned) > 0 and sum(new_aligned) > 0:
                    chi2_statistic, p_value = stats.chisquare(new_aligned, ref_aligned)
                    
                    drift_results['feature_drift'][column] = {
                        'test': 'chi_square',
                        'statistic': float(chi2_statistic),
                        'p_value': float(p_value),
                        'drift_detected': p_value < self.alert_thresholds['data_drift'],
                        'severity': self._calculate_drift_severity(p_value)
                    }
                    
                    if p_value < self.alert_thresholds['data_drift']:
                        drift_detected_count += 1
        
        # Calculate overall drift score
        drift_results['drift_score'] = drift_detected_count / len(common_columns)
        drift_results['overall_drift_detected'] = drift_results['drift_score'] > 0.2  # 20% of features
        
        # Store drift report
        self.drift_reports.append(drift_results)
        
        logger.info(f"Drift detection completed. {drift_detected_count}/{len(common_columns)} features show drift")
        
        return drift_results
    
    def _calculate_drift_severity(self, p_value: float) -> str:
        """Calculate drift severity based on p-value."""
        if p_value < 0.001:
            return 'severe'
        elif p_value < 0.01:
            return 'moderate'
        elif p_value < 0.05:
            return 'mild'
        else:
            return 'none'
    
    def monitor_model_performance(self, y_true: pd.Series, y_pred: np.ndarray, 
                                y_pred_proba: np.ndarray, model_version: str = "current") -> Dict[str, Any]:
        """
        Monitor model performance over time.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            model_version: Version identifier for the model
            
        Returns:
            Dictionary containing performance monitoring results
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        # Calculate current performance metrics
        current_metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba)
        }
        
        performance_record = {
            'timestamp': datetime.now().isoformat(),
            'model_version': model_version,
            'sample_size': len(y_true),
            'metrics': current_metrics,
            'positive_rate': float(y_true.mean()),
            'prediction_positive_rate': float(y_pred.mean()),
            'average_prediction_probability': float(y_pred_proba.mean())
        }
        
        # Compare with historical performance if available
        if self.performance_history:
            latest_historical = self.performance_history[-1]
            performance_comparison = {}
            
            for metric, current_value in current_metrics.items():
                historical_value = latest_historical['metrics'][metric]
                performance_comparison[metric] = {
                    'current': current_value,
                    'historical': historical_value,
                    'change': current_value - historical_value,
                    'relative_change': (current_value - historical_value) / historical_value if historical_value > 0 else 0,
                    'degradation_detected': (current_value - historical_value) < -self.alert_thresholds['performance_drop']
                }
            
            performance_record['comparison'] = performance_comparison
            
            # Check for significant performance degradation
            degradation_count = sum(1 for comp in performance_comparison.values() if comp['degradation_detected'])
            performance_record['performance_alert'] = degradation_count > 0
            
        # Store performance record
        self.performance_history.append(performance_record)
        
        logger.info(f"Performance monitoring completed for model version: {model_version}")
        
        return performance_record
    
    def detect_prediction_drift(self, y_pred_proba_reference: np.ndarray, 
                              y_pred_proba_new: np.ndarray) -> Dict[str, Any]:
        """
        Detect drift in prediction distributions.
        
        Args:
            y_pred_proba_reference: Reference prediction probabilities
            y_pred_proba_new: New prediction probabilities
            
        Returns:
            Dictionary containing prediction drift results
        """
        # Statistical test for prediction distribution drift
        ks_statistic, p_value = stats.ks_2samp(y_pred_proba_reference, y_pred_proba_new)
        
        # Calculate distribution statistics
        ref_stats = {
            'mean': float(np.mean(y_pred_proba_reference)),
            'std': float(np.std(y_pred_proba_reference)),
            'median': float(np.median(y_pred_proba_reference))
        }
        
        new_stats = {
            'mean': float(np.mean(y_pred_proba_new)),
            'std': float(np.std(y_pred_proba_new)),
            'median': float(np.median(y_pred_proba_new))
        }
        
        prediction_drift_results = {
            'timestamp': datetime.now().isoformat(),
            'ks_statistic': float(ks_statistic),
            'p_value': float(p_value),
            'drift_detected': p_value < self.alert_thresholds['prediction_drift'],
            'reference_stats': ref_stats,
            'new_stats': new_stats,
            'mean_shift': new_stats['mean'] - ref_stats['mean'],
            'std_shift': new_stats['std'] - ref_stats['std']
        }
        
        logger.info(f"Prediction drift detection completed. Drift detected: {prediction_drift_results['drift_detected']}")
        
        return prediction_drift_results
    
    def generate_monitoring_report(self, save_dir: str = None) -> Dict[str, Any]:
        """
        Generate comprehensive monitoring report.
        
        Args:
            save_dir: Directory to save the report
            
        Returns:
            Dictionary containing monitoring report
        """
        report = {
            'generated_at': datetime.now().isoformat(),
            'summary': {
                'total_drift_checks': len(self.drift_reports),
                'total_performance_checks': len(self.performance_history),
                'recent_drift_detected': False,
                'recent_performance_degradation': False
            },
            'drift_analysis': {},
            'performance_analysis': {},
            'recommendations': []
        }
        
        # Analyze recent drift reports
        if self.drift_reports:
            recent_drift = self.drift_reports[-1]
            report['summary']['recent_drift_detected'] = recent_drift['overall_drift_detected']
            report['drift_analysis'] = {
                'latest_drift_score': recent_drift['drift_score'],
                'features_with_drift': [
                    feature for feature, result in recent_drift['feature_drift'].items()
                    if result['drift_detected']
                ],
                'drift_severity_distribution': self._get_drift_severity_distribution(recent_drift)
            }
        
        # Analyze recent performance
        if self.performance_history:
            recent_performance = self.performance_history[-1]
            if 'comparison' in recent_performance:
                degraded_metrics = [
                    metric for metric, comp in recent_performance['comparison'].items()
                    if comp['degradation_detected']
                ]
                report['summary']['recent_performance_degradation'] = len(degraded_metrics) > 0
                report['performance_analysis'] = {
                    'degraded_metrics': degraded_metrics,
                    'current_metrics': recent_performance['metrics'],
                    'performance_trends': self._analyze_performance_trends()
                }
        
        # Generate recommendations
        report['recommendations'] = self._generate_monitoring_recommendations(report)
        
        # Save report if directory provided
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            report_path = os.path.join(save_dir, f"monitoring_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Monitoring report saved to {report_path}")
        
        return report
    
    def _get_drift_severity_distribution(self, drift_report: Dict) -> Dict[str, int]:
        """Get distribution of drift severity levels."""
        severity_counts = {'none': 0, 'mild': 0, 'moderate': 0, 'severe': 0}
        
        for feature_drift in drift_report['feature_drift'].values():
            severity = feature_drift['severity']
            severity_counts[severity] += 1
        
        return severity_counts
    
    def _analyze_performance_trends(self) -> Dict[str, Any]:
        """Analyze performance trends over time."""
        if len(self.performance_history) < 2:
            return {'status': 'insufficient_data'}
        
        trends = {}
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        for metric in metrics:
            values = [record['metrics'][metric] for record in self.performance_history]
            
            # Simple trend analysis
            if len(values) >= 3:
                recent_trend = np.mean(values[-3:]) - np.mean(values[-6:-3]) if len(values) >= 6 else 0
                trends[metric] = {
                    'current_value': values[-1],
                    'trend_direction': 'improving' if recent_trend > 0 else 'declining' if recent_trend < 0 else 'stable',
                    'trend_magnitude': abs(recent_trend)
                }
        
        return trends
    
    def _generate_monitoring_recommendations(self, report: Dict) -> List[str]:
        """Generate actionable recommendations based on monitoring results."""
        recommendations = []
        
        # Drift-based recommendations
        if report['summary']['recent_drift_detected']:
            recommendations.append("Data drift detected - consider retraining the model with recent data")
            
            if 'drift_analysis' in report:
                severe_drift_features = [
                    feature for feature, result in self.drift_reports[-1]['feature_drift'].items()
                    if result['severity'] == 'severe'
                ]
                if severe_drift_features:
                    recommendations.append(f"Severe drift detected in features: {severe_drift_features}")
        
        # Performance-based recommendations
        if report['summary']['recent_performance_degradation']:
            recommendations.append("Model performance degradation detected - investigate data quality and model validity")
            
            if 'performance_analysis' in report:
                degraded_metrics = report['performance_analysis']['degraded_metrics']
                if 'roc_auc' in degraded_metrics:
                    recommendations.append("ROC AUC degradation suggests discriminative power loss - consider model retraining")
                if 'recall' in degraded_metrics:
                    recommendations.append("Recall degradation detected - adjust decision threshold or retrain model")
        
        # General recommendations
        if not recommendations:
            recommendations.append("Model monitoring shows stable performance - continue regular monitoring")
        
        return recommendations
    
    def export_prometheus_metrics(self) -> Dict[str, float]:
        """
        Export metrics in Prometheus format.
        
        Returns:
            Dictionary of metrics for Prometheus export
        """
        metrics = {}
        
        # Latest performance metrics
        if self.performance_history:
            latest = self.performance_history[-1]
            for metric_name, value in latest['metrics'].items():
                metrics[f'model_performance_{metric_name}'] = value
            
            metrics['model_prediction_positive_rate'] = latest['prediction_positive_rate']
            metrics['model_average_prediction_probability'] = latest['average_prediction_probability']
        
        # Latest drift metrics
        if self.drift_reports:
            latest_drift = self.drift_reports[-1]
            metrics['model_drift_score'] = latest_drift['drift_score']
            metrics['model_drift_detected'] = float(latest_drift['overall_drift_detected'])
        
        # System metrics
        metrics['model_monitoring_checks_total'] = len(self.performance_history)
        metrics['model_drift_checks_total'] = len(self.drift_reports)
        
        return metrics
    
    def save_monitoring_state(self, save_path: str) -> None:
        """
        Save monitoring state to disk.
        
        Args:
            save_path: Path to save monitoring state
        """
        state = {
            'reference_data': self.reference_data,
            'performance_history': self.performance_history,
            'drift_reports': self.drift_reports,
            'alert_thresholds': self.alert_thresholds,
            'config': self.config
        }
        
        joblib.dump(state, save_path)
        logger.info(f"Monitoring state saved to {save_path}")
    
    def load_monitoring_state(self, load_path: str) -> None:
        """
        Load monitoring state from disk.
        
        Args:
            load_path: Path to load monitoring state from
        """
        state = joblib.load(load_path)
        
        self.reference_data = state.get('reference_data')
        self.performance_history = state.get('performance_history', [])
        self.drift_reports = state.get('drift_reports', [])
        self.alert_thresholds = state.get('alert_thresholds', self.alert_thresholds)
        self.config = state.get('config', {})
        
        logger.info(f"Monitoring state loaded from {load_path}")
    
    def get_monitoring_summary(self) -> Dict[str, Any]:
        """
        Get a summary of monitoring status.
        
        Returns:
            Dictionary with monitoring summary
        """
        return {
            'reference_data_set': self.reference_data is not None,
            'performance_checks': len(self.performance_history),
            'drift_checks': len(self.drift_reports),
            'alert_thresholds': self.alert_thresholds,
            'last_check_timestamp': (
                self.performance_history[-1]['timestamp'] 
                if self.performance_history 
                else None
            ),
            'monitoring_active': len(self.performance_history) > 0 or len(self.drift_reports) > 0
        }
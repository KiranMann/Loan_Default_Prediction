"""
Model evaluation module for loan default prediction.

This module provides comprehensive model evaluation, including performance metrics,
model explainability, and detailed reporting capabilities.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, accuracy_score, precision_score, recall_score,
    f1_score, cohen_kappa_score, matthews_corrcoef, auc, average_precision_score
)
from sklearn.calibration import calibration_curve
import logging
import json
import os
from datetime import datetime
from .mlflow_tracking import get_global_tracker

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation class with detailed metrics and visualizations.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the ModelEvaluator.
        
        Args:
            config: Configuration dictionary for evaluation parameters
        """
        self.config = config or {}
        self.evaluation_results = {}
        self.plots_dir = None
        
    def evaluate_model(self, y_true: pd.Series, y_pred: np.ndarray, 
                      y_pred_proba: np.ndarray, model_name: str = "model") -> Dict[str, Any]:
        """
        Comprehensive model evaluation with multiple metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model being evaluated
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        logger.info(f"Evaluating model: {model_name}")
        
        # Basic classification metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'cohen_kappa': cohen_kappa_score(y_true, y_pred),
            'matthews_corrcoef': matthews_corrcoef(y_true, y_pred)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Detailed confusion matrix metrics
        tn, fp, fn, tp = cm.ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        
        # Specificity and sensitivity
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Positive and negative predictive values
        metrics['positive_predictive_value'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['negative_predictive_value'] = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # Classification report
        class_report = classification_report(y_true, y_pred, output_dict=True)
        metrics['classification_report'] = class_report
        
        # Store evaluation results
        self.evaluation_results[model_name] = {
            'metrics': metrics,
            'y_true': y_true.tolist(),
            'y_pred': y_pred.tolist(),
            'y_pred_proba': y_pred_proba.tolist(),
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Model evaluation completed for {model_name}")
        self._log_key_metrics(metrics)
        
        return metrics
    
    def _log_key_metrics(self, metrics: Dict[str, Any]) -> None:
        """Log key metrics to console."""
        logger.info(f"Key Metrics:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        logger.info(f"  ROC AUC: {metrics['roc_auc']:.4f}")
    
    def plot_confusion_matrix(self, y_true: pd.Series, y_pred: np.ndarray, 
                            model_name: str = "model", save_path: str = None) -> None:
        """
        Plot confusion matrix heatmap.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['No Default', 'Default'],
            yticklabels=['No Default', 'Default']
        )
        
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_roc_curve(self, y_true: pd.Series, y_pred_proba: np.ndarray, 
                      model_name: str = "model", save_path: str = None) -> None:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            save_path: Path to save the plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_precision_recall_curve(self, y_true: pd.Series, y_pred_proba: np.ndarray, 
                                   model_name: str = "model", save_path: str = None) -> None:
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            save_path: Path to save the plot
        """
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, linewidth=2, label=f'{model_name}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_calibration_curve(self, y_true: pd.Series, y_pred_proba: np.ndarray, 
                             model_name: str = "model", save_path: str = None) -> None:
        """
        Plot calibration curve to assess probability calibration.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            save_path: Path to save the plot
        """
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_pred_proba, n_bins=10
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", linewidth=2, label=model_name)
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.title(f'Calibration Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Calibration curve saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_feature_importance(self, feature_importance: Dict[str, float], 
                              model_name: str = "model", top_n: int = 20, 
                              save_path: str = None) -> None:
        """
        Plot feature importance.
        
        Args:
            feature_importance: Dictionary of feature importances
            model_name: Name of the model
            top_n: Number of top features to display
            save_path: Path to save the plot
        """
        if not feature_importance:
            logger.warning("No feature importance data available")
            return
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]
        
        features, importances = zip(*top_features)
        
        plt.figure(figsize=(10, 8))
        y_pos = np.arange(len(features))
        
        plt.barh(y_pos, importances)
        plt.yticks(y_pos, features)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Feature Importances - {model_name}')
        plt.gca().invert_yaxis()  # To display the highest importance at the top
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_evaluation_report(self, model_name: str = "model", 
                                 save_dir: str = None) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            model_name: Name of the model
            save_dir: Directory to save plots and report
            
        Returns:
            Dictionary containing evaluation report
        """
        if model_name not in self.evaluation_results:
            raise ValueError(f"No evaluation results found for model: {model_name}")
        
        results = self.evaluation_results[model_name]
        y_true = np.array(results['y_true'])
        y_pred = np.array(results['y_pred'])
        y_pred_proba = np.array(results['y_pred_proba'])
        
        # Create plots directory if save_dir is provided
        if save_dir:
            self.plots_dir = os.path.join(save_dir, 'plots')
            os.makedirs(self.plots_dir, exist_ok=True)
            
            # Generate all plots
            self.plot_confusion_matrix(
                y_true, y_pred, model_name, 
                os.path.join(self.plots_dir, f'{model_name}_confusion_matrix.png')
            )
            
            self.plot_roc_curve(
                y_true, y_pred_proba, model_name,
                os.path.join(self.plots_dir, f'{model_name}_roc_curve.png')
            )
            
            self.plot_precision_recall_curve(
                y_true, y_pred_proba, model_name,
                os.path.join(self.plots_dir, f'{model_name}_pr_curve.png')
            )
            
            self.plot_calibration_curve(
                y_true, y_pred_proba, model_name,
                os.path.join(self.plots_dir, f'{model_name}_calibration.png')
            )
        
        # Generate text report
        report = self._generate_text_report(model_name)
        
        # Save report if save_dir is provided
        if save_dir:
            report_path = os.path.join(save_dir, f'{model_name}_evaluation_report.txt')
            with open(report_path, 'w') as f:
                f.write(report)
            logger.info(f"Evaluation report saved to {report_path}")
            
            # Save metrics as JSON
            metrics_path = os.path.join(save_dir, f'{model_name}_metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(results['metrics'], f, indent=2)
            logger.info(f"Metrics saved to {metrics_path}")
        
        return {
            'report': report,
            'metrics': results['metrics'],
            'plots_directory': self.plots_dir
        }
    
    def _generate_text_report(self, model_name: str) -> str:
        """
        Generate a text-based evaluation report.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Text report as string
        """
        metrics = self.evaluation_results[model_name]['metrics']
        timestamp = self.evaluation_results[model_name]['timestamp']
        
        report = f"""
MODEL EVALUATION REPORT
{'=' * 50}

Model: {model_name}
Evaluation Date: {timestamp}

CLASSIFICATION METRICS
{'-' * 30}
Accuracy:             {metrics['accuracy']:.4f}
Precision:            {metrics['precision']:.4f}
Recall (Sensitivity): {metrics['recall']:.4f}
Specificity:          {metrics['specificity']:.4f}
F1-Score:             {metrics['f1_score']:.4f}
ROC AUC:              {metrics['roc_auc']:.4f}
Cohen's Kappa:        {metrics['cohen_kappa']:.4f}
Matthews Correlation: {metrics['matthews_corrcoef']:.4f}

CONFUSION MATRIX
{'-' * 30}
True Negatives:  {metrics['true_negatives']}
False Positives: {metrics['false_positives']}
False Negatives: {metrics['false_negatives']}
True Positives:  {metrics['true_positives']}

PREDICTIVE VALUES
{'-' * 30}
Positive Predictive Value: {metrics['positive_predictive_value']:.4f}
Negative Predictive Value: {metrics['negative_predictive_value']:.4f}

BUSINESS IMPACT ANALYSIS
{'-' * 30}
Total Predictions: {metrics['true_negatives'] + metrics['false_positives'] + metrics['false_negatives'] + metrics['true_positives']}
Default Cases Identified: {metrics['true_positives']}
Default Cases Missed: {metrics['false_negatives']}
False Alarms: {metrics['false_positives']}

Cost-Benefit Analysis:
- Correctly Identified Defaults: {metrics['true_positives']} cases
- Missed Defaults (Potential Loss): {metrics['false_negatives']} cases
- False Alarms (Investigation Cost): {metrics['false_positives']} cases
- Correctly Identified Non-Defaults: {metrics['true_negatives']} cases

RECOMMENDATIONS
{'-' * 30}
"""
        
        # Add recommendations based on metrics
        if metrics['recall'] < 0.7:
            report += "- Consider adjusting decision threshold to improve recall (catch more defaults)\n"
        
        if metrics['precision'] < 0.5:
            report += "- High false positive rate - consider feature engineering or model tuning\n"
        
        if metrics['roc_auc'] > 0.8:
            report += "- Excellent discriminative performance (ROC AUC > 0.8)\n"
        elif metrics['roc_auc'] > 0.7:
            report += "- Good discriminative performance (ROC AUC > 0.7)\n"
        else:
            report += "- Consider model improvement strategies (ROC AUC < 0.7)\n"
        
        return report
    
    def compare_models(self, model_names: List[str]) -> pd.DataFrame:
        """
        Compare multiple models side by side.
        
        Args:
            model_names: List of model names to compare
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison_data = []
        
        for model_name in model_names:
            if model_name in self.evaluation_results:
                metrics = self.evaluation_results[model_name]['metrics']
                comparison_data.append({
                    'Model': model_name,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1_score'],
                    'ROC AUC': metrics['roc_auc'],
                    'Cohen Kappa': metrics['cohen_kappa']
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        logger.info("Model Comparison:")
        logger.info("\n" + comparison_df.to_string(index=False))
        
        return comparison_df
    
    def save_evaluation_results(self, save_path: str) -> None:
        """
        Save all evaluation results to a JSON file.
        
        Args:
            save_path: Path to save the results
        """
        with open(save_path, 'w') as f:
            json.dump(self.evaluation_results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {save_path}")
    
    def load_evaluation_results(self, load_path: str) -> None:
        """
        Load evaluation results from a JSON file.
        
        Args:
            load_path: Path to load the results from
        """
        with open(load_path, 'r') as f:
            self.evaluation_results = json.load(f)
        
        logger.info(f"Evaluation results loaded from {load_path}")
    
    def get_model_summary(self, model_name: str) -> Dict[str, Any]:
        """
        Get a summary of model performance.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with model summary
        """
        if model_name not in self.evaluation_results:
            return {'error': f'No results found for model: {model_name}'}
        
        metrics = self.evaluation_results[model_name]['metrics']
        
        return {
            'model_name': model_name,
            'key_metrics': {
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'f1_score': metrics['f1_score'],
                'roc_auc': metrics['roc_auc']
            },
            'confusion_matrix': metrics['confusion_matrix'],
            'total_samples': (
                metrics['true_negatives'] + metrics['false_positives'] +
                metrics['false_negatives'] + metrics['true_positives']
            ),
            'timestamp': self.evaluation_results[model_name]['timestamp']
        }
    
    def evaluate_with_mlflow_tracking(self, model, X_test: pd.DataFrame, y_test: pd.Series,
                                    model_name: str = "loan_default_model",
                                    run_name: str = None) -> Dict[str, Any]:
        """
        Comprehensive model evaluation with MLflow experiment tracking.
        
        Args:
            model: Trained model to evaluate
            X_test: Test features
            y_test: Test target
            model_name: Name for the model
            run_name: Name for the MLflow run
            
        Returns:
            Dictionary containing evaluation results and MLflow run info
        """
        
        # Initialize MLflow tracker
        tracker = get_global_tracker()
        
        if run_name is None:
            run_name = f"loan_default_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Start MLflow run
        run_id = tracker.start_run(
            run_name=run_name,
            tags={
                "pipeline_stage": "model_evaluation",
                "model_name": model_name,
                "evaluation_type": "comprehensive",
                "project": "loan_default_prediction"
            }
        )
        
        try:
            logger.info(f"Starting model evaluation with MLflow tracking - Run ID: {run_id}")
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate comprehensive metrics
            evaluation_metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1_score': f1_score(y_test, y_pred, zero_division=0),
                'matthews_corrcoef': matthews_corrcoef(y_test, y_pred),
                'cohen_kappa': cohen_kappa_score(y_test, y_pred)
            }
            
            # Add probability-based metrics if available
            if y_pred_proba is not None:
                evaluation_metrics.update({
                    'roc_auc': roc_auc_score(y_test, y_pred_proba),
                    'average_precision': average_precision_score(y_test, y_pred_proba)
                })
            
            # Generate confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Generate classification report
            class_report = classification_report(y_test, y_pred, output_dict=True)
            
            # Log metrics to MLflow
            tracker.log_model_evaluation_metrics(
                evaluation_metrics=evaluation_metrics,
                confusion_matrix=cm,
                classification_report=class_report,
                roc_auc_score=evaluation_metrics.get('roc_auc', 0),
                feature_importance=getattr(model, 'feature_importances_', None)
            )
            
            # Generate and save plots
            plot_paths = self._generate_evaluation_plots_mlflow(
                y_test, y_pred, y_pred_proba, cm, model, X_test.columns
            )
            
            # Log plots as artifacts
            for plot_name, plot_path in plot_paths.items():
                if os.path.exists(plot_path):
                    tracker.log_artifact_from_gcs(f"file://{plot_path}", "evaluation_plots")
            
            # Store results
            self.evaluation_results[model_name] = {
                'metrics': evaluation_metrics,
                'confusion_matrix': cm.tolist(),
                'classification_report': class_report,
                'timestamp': datetime.now().isoformat(),
                'mlflow_run_id': run_id,
                'model_name': model_name,
                'test_samples': len(y_test)
            }
            
            logger.info(f"Evaluation completed successfully")
            logger.info(f"Test Accuracy: {evaluation_metrics['accuracy']:.4f}")
            logger.info(f"Test F1 Score: {evaluation_metrics['f1_score']:.4f}")
            if 'roc_auc' in evaluation_metrics:
                logger.info(f"Test ROC AUC: {evaluation_metrics['roc_auc']:.4f}")
            
            # End MLflow run
            tracker.end_run(status="FINISHED")
            
            return {
                'metrics': evaluation_metrics,
                'confusion_matrix': cm,
                'classification_report': class_report,
                'mlflow_run_id': run_id,
                'plot_paths': plot_paths
            }
            
        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}")
            tracker.end_run(status="FAILED")
            raise e
    
    def _generate_evaluation_plots_mlflow(self, y_true, y_pred, y_pred_proba, cm, model, feature_names):
        """Generate evaluation plots for MLflow logging"""
        plot_paths = {}
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        
        # Create plots directory
        os.makedirs('/tmp/evaluation_plots', exist_ok=True)
        
        # 1. Confusion Matrix Heatmap
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Default', 'Default'],
                   yticklabels=['No Default', 'Default'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        cm_path = '/tmp/evaluation_plots/confusion_matrix.png'
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths['confusion_matrix'] = cm_path
        
        # 2. ROC Curve (if probabilities available)
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc="lower right")
            
            roc_path = '/tmp/evaluation_plots/roc_curve.png'
            plt.savefig(roc_path, dpi=300, bbox_inches='tight')
            plt.close()
            plot_paths['roc_curve'] = roc_path
            
            # 3. Precision-Recall Curve
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
            avg_precision = average_precision_score(y_true, y_pred_proba)
            
            plt.figure(figsize=(8, 6))
            plt.plot(recall, precision, color='blue', lw=2, 
                    label=f'Precision-Recall curve (AP = {avg_precision:.2f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curve')
            plt.legend(loc="lower left")
            
            pr_path = '/tmp/evaluation_plots/precision_recall_curve.png'
            plt.savefig(pr_path, dpi=300, bbox_inches='tight')
            plt.close()
            plot_paths['precision_recall_curve'] = pr_path
        
        # 4. Feature Importance (if available)
        if hasattr(model, 'feature_importances_') and len(feature_names) > 0:
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(10)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(data=importance_df, y='feature', x='importance')
            plt.title('Top 10 Feature Importance')
            plt.xlabel('Importance')
            
            fi_path = '/tmp/evaluation_plots/feature_importance.png'
            plt.savefig(fi_path, dpi=300, bbox_inches='tight')
            plt.close()
            plot_paths['feature_importance'] = fi_path
        
        return plot_paths
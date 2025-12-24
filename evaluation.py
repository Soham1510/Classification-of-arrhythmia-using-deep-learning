"""
Model Evaluation and Metrics for ECG Arrhythmia Classification
Comprehensive evaluation tools and metrics calculation
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Comprehensive model evaluation for ECG arrhythmia classification"""
    
    def __init__(self, class_names: List[str] = None):
        self.class_names = class_names or [
            'Normal', 'AFib', 'AFlutter', 'PVC', 'VT', 'SVT',
            'First_AVB', 'Second_AVB', 'Third_AVB', 'BBB', 'ST_T', 'Other'
        ]
        self.num_classes = len(self.class_names)
        
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      y_pred_proba: np.ndarray = None) -> Dict[str, Any]:
        """
        Comprehensive model evaluation
        
        Args:
            y_true: True labels (one-hot encoded or class indices)
            y_pred: Predicted labels (one-hot encoded or class indices)
            y_pred_proba: Prediction probabilities (optional)
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        # Convert to class indices if needed
        if y_true.ndim > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true
            
        if y_pred.ndim > 1:
            y_pred_classes = np.argmax(y_pred, axis=1)
        else:
            y_pred_classes = y_pred
        
        # Basic metrics
        accuracy = accuracy_score(y_true_classes, y_pred_classes)
        precision = precision_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
        recall = recall_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
        f1 = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true_classes, y_pred_classes, average=None, zero_division=0)
        recall_per_class = recall_score(y_true_classes, y_pred_classes, average=None, zero_division=0)
        f1_per_class = f1_score(y_true_classes, y_pred_classes, average=None, zero_division=0)
        
        # Top-k accuracy
        top3_accuracy = self._calculate_top_k_accuracy(y_true_classes, y_pred_proba, k=3)
        top5_accuracy = self._calculate_top_k_accuracy(y_true_classes, y_pred_proba, k=5)
        
        # Confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        # Classification report
        class_report = classification_report(y_true_classes, y_pred_classes, 
                                           target_names=self.class_names, 
                                           output_dict=True, zero_division=0)
        
        # ROC and PR curves (if probabilities available)
        roc_metrics = {}
        pr_metrics = {}
        
        if y_pred_proba is not None:
            roc_metrics = self._calculate_roc_metrics(y_true_classes, y_pred_proba)
            pr_metrics = self._calculate_pr_metrics(y_true_classes, y_pred_proba)
        
        # Compile results
        results = {
            'overall_metrics': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'top3_accuracy': top3_accuracy,
                'top5_accuracy': top5_accuracy
            },
            'per_class_metrics': {
                'precision': precision_per_class.tolist(),
                'recall': recall_per_class.tolist(),
                'f1_score': f1_per_class.tolist()
            },
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'roc_metrics': roc_metrics,
            'pr_metrics': pr_metrics,
            'class_names': self.class_names
        }
        
        return results
    
    def _calculate_top_k_accuracy(self, y_true: np.ndarray, y_pred_proba: np.ndarray, k: int) -> float:
        """Calculate top-k accuracy"""
        if y_pred_proba is None:
            return 0.0
            
        top_k_pred = np.argsort(y_pred_proba, axis=1)[:, -k:]
        correct = 0
        
        for i in range(len(y_true)):
            if y_true[i] in top_k_pred[i]:
                correct += 1
        
        return correct / len(y_true)
    
    def _calculate_roc_metrics(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, Any]:
        """Calculate ROC curve metrics"""
        # Binarize labels for multi-class ROC
        y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
        
        # Calculate ROC for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(self.num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Calculate micro and macro averages
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_proba.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Macro average
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(self.num_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(self.num_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= self.num_classes
        
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
        
        return {
            'fpr': {str(k): v.tolist() for k, v in fpr.items()},
            'tpr': {str(k): v.tolist() for k, v in tpr.items()},
            'auc': {str(k): v for k, v in roc_auc.items()}
        }
    
    def _calculate_pr_metrics(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, Any]:
        """Calculate Precision-Recall curve metrics"""
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
        
        # Calculate PR for each class
        precision = dict()
        recall = dict()
        average_precision = dict()
        
        for i in range(self.num_classes):
            precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_pred_proba[:, i])
            average_precision[i] = average_precision_score(y_true_bin[:, i], y_pred_proba[:, i])
        
        # Micro average
        precision["micro"], recall["micro"], _ = precision_recall_curve(
            y_true_bin.ravel(), y_pred_proba.ravel()
        )
        average_precision["micro"] = average_precision_score(y_true_bin, y_pred_proba, average="micro")
        
        # Macro average
        average_precision["macro"] = np.mean(list(average_precision.values())[:-1])
        
        return {
            'precision': {str(k): v.tolist() for k, v in precision.items()},
            'recall': {str(k): v.tolist() for k, v in recall.items()},
            'average_precision': {str(k): v for k, v in average_precision.items()}
        }
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = None, 
                            figsize: Tuple[int, int] = (12, 10)) -> None:
        """Plot confusion matrix"""
        plt.figure(figsize=figsize)
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create heatmap
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        
        plt.title('Normalized Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curves(self, roc_metrics: Dict[str, Any], save_path: str = None,
                       figsize: Tuple[int, int] = (15, 10)) -> None:
        """Plot ROC curves for all classes"""
        plt.figure(figsize=figsize)
        
        # Plot ROC for each class
        for i in range(self.num_classes):
            fpr = np.array(roc_metrics['fpr'][str(i)])
            tpr = np.array(roc_metrics['tpr'][str(i)])
            auc_score = roc_metrics['auc'][str(i)]
            
            plt.plot(fpr, tpr, label=f'{self.class_names[i]} (AUC = {auc_score:.3f})')
        
        # Plot micro and macro averages
        fpr_micro = np.array(roc_metrics['fpr']['micro'])
        tpr_micro = np.array(roc_metrics['tpr']['micro'])
        auc_micro = roc_metrics['auc']['micro']
        
        fpr_macro = np.array(roc_metrics['fpr']['macro'])
        tpr_macro = np.array(roc_metrics['tpr']['macro'])
        auc_macro = roc_metrics['auc']['macro']
        
        plt.plot(fpr_micro, tpr_micro, '--', label=f'Micro-average (AUC = {auc_micro:.3f})')
        plt.plot(fpr_macro, tpr_macro, '--', label=f'Macro-average (AUC = {auc_macro:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves for All Classes')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_precision_recall_curves(self, pr_metrics: Dict[str, Any], save_path: str = None,
                                   figsize: Tuple[int, int] = (15, 10)) -> None:
        """Plot Precision-Recall curves for all classes"""
        plt.figure(figsize=figsize)
        
        # Plot PR for each class
        for i in range(self.num_classes):
            precision = np.array(pr_metrics['precision'][str(i)])
            recall = np.array(pr_metrics['recall'][str(i)])
            ap = pr_metrics['average_precision'][str(i)]
            
            plt.plot(recall, precision, label=f'{self.class_names[i]} (AP = {ap:.3f})')
        
        # Plot micro and macro averages
        precision_micro = np.array(pr_metrics['precision']['micro'])
        recall_micro = np.array(pr_metrics['recall']['micro'])
        ap_micro = pr_metrics['average_precision']['micro']
        
        plt.plot(recall_micro, precision_micro, '--', label=f'Micro-average (AP = {ap_micro:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves for All Classes')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_class_performance(self, results: Dict[str, Any], save_path: str = None,
                             figsize: Tuple[int, int] = (15, 8)) -> None:
        """Plot per-class performance metrics"""
        metrics = results['per_class_metrics']
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Precision
        axes[0].bar(self.class_names, metrics['precision'])
        axes[0].set_title('Precision per Class')
        axes[0].set_ylabel('Precision')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Recall
        axes[1].bar(self.class_names, metrics['recall'])
        axes[1].set_title('Recall per Class')
        axes[1].set_ylabel('Recall')
        axes[1].tick_params(axis='x', rotation=45)
        
        # F1-Score
        axes[2].bar(self.class_names, metrics['f1_score'])
        axes[2].set_title('F1-Score per Class')
        axes[2].set_ylabel('F1-Score')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_metrics_comparison(self, results_list: List[Dict[str, Any]], 
                              model_names: List[str], save_path: str = None,
                              figsize: Tuple[int, int] = (15, 10)) -> None:
        """Plot comparison of metrics across different models"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'top3_accuracy']
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            values = [results['overall_metrics'][metric] for results in results_list]
            axes[i].bar(model_names, values)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel(metric.replace("_", " ").title())
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for j, v in enumerate(values):
                axes[i].text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # Remove empty subplot
        axes[-1].remove()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_evaluation_report(self, results: Dict[str, Any], 
                                 save_path: str = None) -> str:
        """Generate comprehensive evaluation report"""
        report = []
        report.append("=" * 80)
        report.append("ECG ARRHYTHMIA CLASSIFICATION - MODEL EVALUATION REPORT")
        report.append("=" * 80)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Overall metrics
        report.append("OVERALL PERFORMANCE METRICS")
        report.append("-" * 40)
        overall = results['overall_metrics']
        for metric, value in overall.items():
            report.append(f"{metric.replace('_', ' ').title()}: {value:.4f}")
        report.append("")
        
        # Per-class metrics
        report.append("PER-CLASS PERFORMANCE METRICS")
        report.append("-" * 40)
        per_class = results['per_class_metrics']
        
        # Create DataFrame for better formatting
        df = pd.DataFrame({
            'Class': self.class_names,
            'Precision': per_class['precision'],
            'Recall': per_class['recall'],
            'F1-Score': per_class['f1_score']
        })
        
        report.append(df.to_string(index=False, float_format='%.4f'))
        report.append("")
        
        # Classification report
        report.append("DETAILED CLASSIFICATION REPORT")
        report.append("-" * 40)
        class_report = results['classification_report']
        
        # Convert to DataFrame for better formatting
        report_df = pd.DataFrame(class_report).transpose()
        report.append(report_df.to_string(float_format='%.4f'))
        report.append("")
        
        # ROC metrics summary
        if results['roc_metrics']:
            report.append("ROC-AUC SUMMARY")
            report.append("-" * 40)
            roc_auc = results['roc_metrics']['auc']
            for class_name, auc_score in roc_auc.items():
                if class_name in ['micro', 'macro']:
                    report.append(f"{class_name.title()}-average AUC: {auc_score:.4f}")
                else:
                    idx = int(class_name)
                    report.append(f"{self.class_names[idx]} AUC: {auc_score:.4f}")
            report.append("")
        
        # PR metrics summary
        if results['pr_metrics']:
            report.append("PRECISION-RECALL SUMMARY")
            report.append("-" * 40)
            pr_ap = results['pr_metrics']['average_precision']
            for class_name, ap_score in pr_ap.items():
                if class_name in ['micro', 'macro']:
                    report.append(f"{class_name.title()}-average AP: {ap_score:.4f}")
                else:
                    idx = int(class_name)
                    report.append(f"{self.class_names[idx]} AP: {ap_score:.4f}")
            report.append("")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Evaluation report saved to {save_path}")
        
        return report_text
    
    def save_evaluation_results(self, results: Dict[str, Any], save_path: str) -> None:
        """Save evaluation results to JSON file"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Evaluation results saved to {save_path}")


class ModelComparison:
    """Compare multiple models and generate comparison reports"""
    
    def __init__(self, class_names: List[str] = None):
        self.evaluator = ModelEvaluator(class_names)
        self.comparison_results = {}
    
    def add_model(self, model_name: str, y_true: np.ndarray, y_pred: np.ndarray,
                  y_pred_proba: np.ndarray = None) -> None:
        """Add model results for comparison"""
        results = self.evaluator.evaluate_model(y_true, y_pred, y_pred_proba)
        self.comparison_results[model_name] = results
    
    def generate_comparison_report(self, save_path: str = None) -> str:
        """Generate comprehensive comparison report"""
        if not self.comparison_results:
            return "No models added for comparison."
        
        report = []
        report.append("=" * 80)
        report.append("ECG ARRHYTHMIA CLASSIFICATION - MODEL COMPARISON REPORT")
        report.append("=" * 80)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Overall metrics comparison
        report.append("OVERALL METRICS COMPARISON")
        report.append("-" * 50)
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'top3_accuracy']
        comparison_data = []
        
        for model_name, results in self.comparison_results.items():
            row = [model_name]
            for metric in metrics:
                row.append(results['overall_metrics'][metric])
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data, 
                         columns=['Model'] + [m.replace('_', ' ').title() for m in metrics])
        report.append(df.to_string(index=False, float_format='%.4f'))
        report.append("")
        
        # Best performing model for each metric
        report.append("BEST PERFORMING MODELS")
        report.append("-" * 30)
        for metric in metrics:
            best_model = max(self.comparison_results.keys(), 
                           key=lambda x: self.comparison_results[x]['overall_metrics'][metric])
            best_score = self.comparison_results[best_model]['overall_metrics'][metric]
            report.append(f"{metric.replace('_', ' ').title()}: {best_model} ({best_score:.4f})")
        report.append("")
        
        # Per-class comparison
        report.append("PER-CLASS F1-SCORE COMPARISON")
        report.append("-" * 40)
        
        class_f1_data = []
        for model_name, results in self.comparison_results.items():
            row = [model_name] + results['per_class_metrics']['f1_score']
            class_f1_data.append(row)
        
        class_df = pd.DataFrame(class_f1_data, 
                               columns=['Model'] + self.evaluator.class_names)
        report.append(class_df.to_string(index=False, float_format='%.4f'))
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Comparison report saved to {save_path}")
        
        return report_text
    
    def plot_comparison_charts(self, save_path: str = None) -> None:
        """Plot comparison charts for all models"""
        if not self.comparison_results:
            print("No models added for comparison.")
            return
        
        # Overall metrics comparison
        self.evaluator.plot_metrics_comparison(
            list(self.comparison_results.values()),
            list(self.comparison_results.keys()),
            save_path=save_path
        )
        
        # Per-class F1-score comparison
        plt.figure(figsize=(15, 8))
        
        models = list(self.comparison_results.keys())
        x = np.arange(len(self.evaluator.class_names))
        width = 0.8 / len(models)
        
        for i, model_name in enumerate(models):
            f1_scores = self.comparison_results[model_name]['per_class_metrics']['f1_score']
            plt.bar(x + i * width, f1_scores, width, label=model_name)
        
        plt.xlabel('Classes')
        plt.ylabel('F1-Score')
        plt.title('F1-Score Comparison Across Classes')
        plt.xticks(x + width * (len(models) - 1) / 2, self.evaluator.class_names, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path.replace('.png', '_class_comparison.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()

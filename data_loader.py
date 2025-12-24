"""
Data Loading and Management for ECG Arrhythmia Classification
Handles loading, preprocessing, and management of ECG datasets
"""

import numpy as np
import pandas as pd
import os
import json
from typing import Tuple, List, Dict, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class ECGDataLoader:
    """Data loader for ECG arrhythmia classification datasets"""
    
    def __init__(self, data_path: str = "data/"):
        self.data_path = data_path
        self.label_encoder = LabelEncoder()
        self.class_names = [
            'Normal', 'AFib', 'AFlutter', 'PVC', 'VT', 'SVT',
            'First_AVB', 'Second_AVB', 'Third_AVB', 'BBB', 'ST_T', 'Other'
        ]
        
    def load_mit_bih_dataset(self, dataset_type: str = "arrhythmia") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load MIT-BIH Arrhythmia Database (simulated for demonstration)
        
        Args:
            dataset_type: Type of dataset to load
            
        Returns:
            Tuple of (signals, labels)
        """
        # For demonstration, we'll create synthetic data that mimics MIT-BIH
        # In a real implementation, this would load actual MIT-BIH data
        
        n_samples = 1000
        sampling_rate = 360
        duration = 10.0
        
        signals = []
        labels = []
        
        # Generate synthetic MIT-BIH-like data
        for i in range(n_samples):
            # Create time vector
            t = np.linspace(0, duration, int(sampling_rate * duration))
            
            # Select arrhythmia type based on MIT-BIH distribution
            arrhythmia_type = np.random.choice(self.class_names, p=[
                0.4, 0.15, 0.05, 0.1, 0.05, 0.05, 0.05, 0.05, 0.02, 0.03, 0.03, 0.02
            ])
            
            # Generate signal based on arrhythmia type
            signal = self._generate_mit_bih_signal(t, arrhythmia_type)
            signals.append(signal)
            labels.append(arrhythmia_type)
        
        return np.array(signals), np.array(labels)
    
    def _generate_mit_bih_signal(self, t: np.ndarray, arrhythmia_type: str) -> np.ndarray:
        """Generate synthetic MIT-BIH-like signal for specific arrhythmia type"""
        
        if arrhythmia_type == 'Normal':
            # Normal sinus rhythm
            signal = np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'AFib':
            # Atrial fibrillation - irregular rhythm
            signal = np.sin(2 * np.pi * 1.5 * t + np.random.randn() * 0.5) + 0.2 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'AFlutter':
            # Atrial flutter - sawtooth pattern
            signal = np.sin(2 * np.pi * 3.0 * t) + 0.15 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'PVC':
            # Premature ventricular contractions
            signal = np.sin(2 * np.pi * 1.2 * t)
            # Add PVC beats
            pvc_indices = np.random.choice(len(t), size=5, replace=False)
            for idx in pvc_indices:
                signal[idx:idx+15] += 2 * np.sin(2 * np.pi * 0.8 * t[idx:idx+15])
            signal += 0.1 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'VT':
            # Ventricular tachycardia
            signal = np.sin(2 * np.pi * 2.5 * t) + 0.2 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'SVT':
            # Supraventricular tachycardia
            signal = np.sin(2 * np.pi * 2.0 * t) + 0.15 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'First_AVB':
            # First degree AV block - prolonged PR interval
            signal = np.sin(2 * np.pi * 1.0 * t) + 0.1 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'Second_AVB':
            # Second degree AV block - dropped beats
            signal = np.sin(2 * np.pi * 1.2 * t)
            # Drop some beats
            drop_indices = np.random.choice(len(t), size=3, replace=False)
            for idx in drop_indices:
                signal[idx:idx+20] *= 0.1
            signal += 0.1 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'Third_AVB':
            # Third degree AV block - complete dissociation
            signal = np.sin(2 * np.pi * 0.8 * t) + 0.2 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'BBB':
            # Bundle branch block - widened QRS
            signal = np.sin(2 * np.pi * 1.1 * t) + 0.15 * np.random.randn(len(t))
            
        elif arrhythmia_type == 'ST_T':
            # ST-T changes
            signal = np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))
            
        else:  # Other
            signal = np.sin(2 * np.pi * (1.0 + np.random.randn() * 0.3) * t) + 0.15 * np.random.randn(len(t))
        
        # Add baseline noise
        signal += 0.05 * np.random.randn(len(t))
        
        return signal
    
    def load_physionet_dataset(self, dataset_name: str = "challenge2017") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load PhysioNet Challenge datasets (simulated)
        
        Args:
            dataset_name: Name of the PhysioNet dataset
            
        Returns:
            Tuple of (signals, labels)
        """
        # Simulate PhysioNet Challenge 2017 data
        n_samples = 800
        sampling_rate = 300  # PhysioNet uses 300 Hz
        duration = 30.0  # 30-second recordings
        
        signals = []
        labels = []
        
        for i in range(n_samples):
            t = np.linspace(0, duration, int(sampling_rate * duration))
            
            # PhysioNet Challenge 2017 classes
            arrhythmia_type = np.random.choice(self.class_names, p=[
                0.3, 0.25, 0.1, 0.1, 0.05, 0.05, 0.05, 0.03, 0.02, 0.03, 0.02, 0.0
            ])
            
            signal = self._generate_physionet_signal(t, arrhythmia_type)
            signals.append(signal)
            labels.append(arrhythmia_type)
        
        return np.array(signals), np.array(labels)
    
    def _generate_physionet_signal(self, t: np.ndarray, arrhythmia_type: str) -> np.ndarray:
        """Generate synthetic PhysioNet-like signal"""
        # Similar to MIT-BIH but with PhysioNet characteristics
        return self._generate_mit_bih_signal(t, arrhythmia_type)
    
    def load_custom_dataset(self, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load custom ECG dataset from file
        
        Args:
            file_path: Path to the dataset file
            
        Returns:
            Tuple of (signals, labels)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        # Load based on file extension
        if file_path.endswith('.csv'):
            return self._load_csv_dataset(file_path)
        elif file_path.endswith('.npz'):
            return self._load_npz_dataset(file_path)
        elif file_path.endswith('.json'):
            return self._load_json_dataset(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
    
    def _load_csv_dataset(self, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from CSV file"""
        df = pd.read_csv(file_path)
        
        # Assume first column is labels, rest are signal data
        labels = df.iloc[:, 0].values
        signals = df.iloc[:, 1:].values
        
        return signals, labels
    
    def _load_npz_dataset(self, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from NPZ file"""
        data = np.load(file_path)
        return data['signals'], data['labels']
    
    def _load_json_dataset(self, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from JSON file"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        signals = np.array(data['signals'])
        labels = np.array(data['labels'])
        
        return signals, labels
    
    def save_dataset(self, signals: np.ndarray, labels: np.ndarray, 
                    file_path: str, format: str = 'npz') -> None:
        """
        Save dataset to file
        
        Args:
            signals: ECG signals
            labels: Corresponding labels
            file_path: Output file path
            format: File format ('npz', 'csv', 'json')
        """
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        if format == 'npz':
            np.savez(file_path, signals=signals, labels=labels)
        elif format == 'csv':
            # Combine signals and labels
            data = np.column_stack([labels, signals])
            df = pd.DataFrame(data)
            df.to_csv(file_path, index=False)
        elif format == 'json':
            data = {
                'signals': signals.tolist(),
                'labels': labels.tolist()
            }
            with open(file_path, 'w') as f:
                json.dump(data, f)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def split_dataset(self, signals: np.ndarray, labels: np.ndarray,
                     train_ratio: float = 0.7, val_ratio: float = 0.15,
                     test_ratio: float = 0.15, random_state: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split dataset into train, validation, and test sets
        
        Args:
            signals: ECG signals
            labels: Corresponding labels
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
            random_state: Random seed
            
        Returns:
            Dictionary with train, val, test splits
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")
        
        # First split: train vs (val + test)
        X_temp, X_test, y_temp, y_test = train_test_split(
            signals, labels, test_size=test_ratio, random_state=random_state, stratify=labels
        )
        
        # Second split: train vs val
        val_size = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
        )
        
        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
    
    def get_class_distribution(self, labels: np.ndarray) -> Dict[str, int]:
        """
        Get class distribution in the dataset
        
        Args:
            labels: Dataset labels
            
        Returns:
            Dictionary with class counts
        """
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))
    
    def balance_dataset(self, signals: np.ndarray, labels: np.ndarray,
                       method: str = 'undersample') -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance dataset using various methods
        
        Args:
            signals: ECG signals
            labels: Corresponding labels
            method: Balancing method ('undersample', 'oversample', 'smote')
            
        Returns:
            Balanced dataset
        """
        from collections import Counter
        
        class_counts = Counter(labels)
        min_count = min(class_counts.values())
        
        if method == 'undersample':
            # Undersample majority classes
            balanced_signals = []
            balanced_labels = []
            
            for class_name in class_counts.keys():
                class_indices = np.where(labels == class_name)[0]
                selected_indices = np.random.choice(class_indices, min_count, replace=False)
                balanced_signals.extend(signals[selected_indices])
                balanced_labels.extend(labels[selected_indices])
            
            return np.array(balanced_signals), np.array(balanced_labels)
        
        elif method == 'oversample':
            # Oversample minority classes
            max_count = max(class_counts.values())
            balanced_signals = []
            balanced_labels = []
            
            for class_name in class_counts.keys():
                class_indices = np.where(labels == class_name)[0]
                # Repeat samples to reach max_count
                repeat_times = max_count // len(class_indices)
                remainder = max_count % len(class_indices)
                
                selected_indices = np.tile(class_indices, repeat_times)
                if remainder > 0:
                    additional_indices = np.random.choice(class_indices, remainder, replace=False)
                    selected_indices = np.concatenate([selected_indices, additional_indices])
                
                balanced_signals.extend(signals[selected_indices])
                balanced_labels.extend(labels[selected_indices])
            
            return np.array(balanced_signals), np.array(balanced_labels)
        
        else:
            raise ValueError(f"Unsupported balancing method: {method}")
    
    def create_data_summary(self, signals: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """
        Create comprehensive data summary
        
        Args:
            signals: ECG signals
            labels: Corresponding labels
            
        Returns:
            Dictionary with data summary
        """
        summary = {
            'total_samples': len(signals),
            'signal_length': signals.shape[1] if len(signals.shape) > 1 else len(signals[0]),
            'num_classes': len(np.unique(labels)),
            'class_distribution': self.get_class_distribution(labels),
            'signal_statistics': {
                'mean': np.mean(signals),
                'std': np.std(signals),
                'min': np.min(signals),
                'max': np.max(signals)
            },
            'class_names': self.class_names
        }
        
        return summary


# Utility functions for data management
def create_sample_dataset(n_samples: int = 1000, 
                         sampling_rate: int = 360,
                         duration: float = 10.0,
                         save_path: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a sample ECG dataset for demonstration
    
    Args:
        n_samples: Number of samples to generate
        sampling_rate: Sampling rate in Hz
        duration: Duration of each recording in seconds
        save_path: Optional path to save the dataset
        
    Returns:
        Tuple of (signals, labels)
    """
    loader = ECGDataLoader()
    signals, labels = loader.load_mit_bih_dataset()
    
    if save_path:
        loader.save_dataset(signals, labels, save_path)
        print(f"Sample dataset saved to {save_path}")
    
    return signals, labels


def load_demo_dataset() -> Tuple[np.ndarray, np.ndarray]:
    """Load or create a demo dataset"""
    demo_path = "data/demo_dataset.npz"
    
    if os.path.exists(demo_path):
        loader = ECGDataLoader()
        return loader._load_npz_dataset(demo_path)
    else:
        return create_sample_dataset(save_path=demo_path)

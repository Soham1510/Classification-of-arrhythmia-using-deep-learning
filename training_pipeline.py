"""
Training Pipeline for ECG Arrhythmia Classification
Includes data augmentation, training loops, and model evaluation
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List, Any, Optional
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataAugmentation:
    """Data augmentation techniques for ECG spectral images"""
    
    def __init__(self):
        self.augmentation_methods = {
            'rotation': self._rotate_image,
            'flip': self._flip_image,
            'noise': self._add_noise,
            'brightness': self._adjust_brightness,
            'contrast': self._adjust_contrast,
            'zoom': self._zoom_image,
            'shift': self._shift_image
        }
    
    def _rotate_image(self, image: np.ndarray, angle_range: Tuple[float, float] = (-15, 15)) -> np.ndarray:
        """Rotate image by random angle"""
        angle = np.random.uniform(angle_range[0], angle_range[1])
        return tf.image.rot90(image, k=int(angle // 90)) if abs(angle) > 45 else image
    
    def _flip_image(self, image: np.ndarray, flip_prob: float = 0.5) -> np.ndarray:
        """Randomly flip image horizontally or vertically"""
        if np.random.random() < flip_prob:
            if np.random.random() < 0.5:
                return np.fliplr(image)
            else:
                return np.flipud(image)
        return image
    
    def _add_noise(self, image: np.ndarray, noise_factor: float = 0.1) -> np.ndarray:
        """Add Gaussian noise to image"""
        noise = np.random.normal(0, noise_factor, image.shape)
        return np.clip(image + noise, 0, 1)
    
    def _adjust_brightness(self, image: np.ndarray, brightness_range: Tuple[float, float] = (0.8, 1.2)) -> np.ndarray:
        """Adjust image brightness"""
        factor = np.random.uniform(brightness_range[0], brightness_range[1])
        return np.clip(image * factor, 0, 1)
    
    def _adjust_contrast(self, image: np.ndarray, contrast_range: Tuple[float, float] = (0.8, 1.2)) -> np.ndarray:
        """Adjust image contrast"""
        factor = np.random.uniform(contrast_range[0], contrast_range[1])
        mean = np.mean(image)
        return np.clip((image - mean) * factor + mean, 0, 1)
    
    def _zoom_image(self, image: np.ndarray, zoom_range: Tuple[float, float] = (0.9, 1.1)) -> np.ndarray:
        """Zoom image in/out"""
        zoom_factor = np.random.uniform(zoom_range[0], zoom_range[1])
        h, w = image.shape[:2]
        new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
        
        if zoom_factor > 1:
            # Crop center
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            return image[start_h:start_h+h, start_w:start_w+w]
        else:
            # Pad with zeros
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded = np.zeros_like(image)
            padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = image[:new_h, :new_w]
            return padded
    
    def _shift_image(self, image: np.ndarray, shift_range: Tuple[float, float] = (-0.1, 0.1)) -> np.ndarray:
        """Shift image horizontally and vertically"""
        h, w = image.shape[:2]
        shift_h = int(np.random.uniform(shift_range[0], shift_range[1]) * h)
        shift_w = int(np.random.uniform(shift_range[0], shift_range[1]) * w)
        
        shifted = np.zeros_like(image)
        start_h = max(0, shift_h)
        end_h = min(h, h + shift_h)
        start_w = max(0, shift_w)
        end_w = min(w, w + shift_w)
        
        orig_start_h = max(0, -shift_h)
        orig_end_h = orig_start_h + (end_h - start_h)
        orig_start_w = max(0, -shift_w)
        orig_end_w = orig_start_w + (end_w - start_w)
        
        shifted[start_h:end_h, start_w:end_w] = image[orig_start_h:orig_end_h, orig_start_w:orig_end_w]
        return shifted
    
    def augment_image(self, image: np.ndarray, methods: List[str] = None, 
                     num_augmentations: int = 1) -> List[np.ndarray]:
        """
        Apply data augmentation to image
        
        Args:
            image: Input image
            methods: List of augmentation methods to apply
            num_augmentations: Number of augmented versions to generate
            
        Returns:
            List of augmented images
        """
        if methods is None:
            methods = list(self.augmentation_methods.keys())
        
        augmented_images = []
        
        for _ in range(num_augmentations):
            aug_image = image.copy()
            
            # Apply random augmentations
            selected_methods = np.random.choice(methods, 
                                              size=np.random.randint(1, len(methods) + 1),
                                              replace=False)
            
            for method in selected_methods:
                if method in self.augmentation_methods:
                    aug_image = self.augmentation_methods[method](aug_image)
            
            augmented_images.append(aug_image)
        
        return augmented_images


class TrainingPipeline:
    """Training pipeline for ECG arrhythmia classification models"""
    
    def __init__(self, model: keras.Model, model_name: str = "ECG_Model"):
        self.model = model
        self.model_name = model_name
        self.history = None
        self.class_weights = None
        self.label_encoder = LabelEncoder()
        self.augmentation = DataAugmentation()
        
        # Callbacks
        self.callbacks = []
        
    def prepare_data(self, X: np.ndarray, y: np.ndarray, 
                    test_size: float = 0.2, 
                    val_size: float = 0.2,
                    augment_data: bool = True,
                    augmentation_factor: int = 2) -> Tuple[np.ndarray, np.ndarray, 
                                                          np.ndarray, np.ndarray, 
                                                          np.ndarray, np.ndarray]:
        """
        Prepare data for training
        
        Args:
            X: Input features (spectral images)
            y: Target labels
            test_size: Fraction of data for testing
            val_size: Fraction of training data for validation
            augment_data: Whether to apply data augmentation
            augmentation_factor: How many augmented samples per original sample
            
        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = keras.utils.to_categorical(y_encoded)
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_categorical, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=42, stratify=np.argmax(y_temp, axis=1)
        )
        
        # Data augmentation
        if augment_data:
            X_train_aug, y_train_aug = self._augment_dataset(X_train, y_train, augmentation_factor)
            X_train = np.concatenate([X_train, X_train_aug], axis=0)
            y_train = np.concatenate([y_train, y_train_aug], axis=0)
        
        # Compute class weights for imbalanced data
        self.class_weights = self._compute_class_weights(y_train)
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Validation set size: {X_val.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        print(f"Number of classes: {y_categorical.shape[1]}")
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def _augment_dataset(self, X: np.ndarray, y: np.ndarray, 
                        augmentation_factor: int) -> Tuple[np.ndarray, np.ndarray]:
        """Augment dataset with synthetic samples"""
        X_augmented = []
        y_augmented = []
        
        for i in range(len(X)):
            # Generate augmented versions
            aug_images = self.augmentation.augment_image(
                X[i], num_augmentations=augmentation_factor
            )
            
            X_augmented.extend(aug_images)
            y_augmented.extend([y[i]] * augmentation_factor)
        
        return np.array(X_augmented), np.array(y_augmented)
    
    def _compute_class_weights(self, y: np.ndarray) -> Dict[int, float]:
        """Compute class weights for imbalanced data"""
        class_indices = np.argmax(y, axis=1)
        classes = np.unique(class_indices)
        weights = compute_class_weight('balanced', classes=classes, y=class_indices)
        return dict(zip(classes, weights))
    
    def setup_callbacks(self, save_path: str = "models/", 
                       patience: int = 10,
                       monitor: str = 'val_accuracy') -> List[keras.callbacks.Callback]:
        """Setup training callbacks"""
        
        # Create save directory
        os.makedirs(save_path, exist_ok=True)
        
        # Model checkpoint
        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(save_path, f"{self.model_name}_best.h5"),
            monitor=monitor,
            save_best_only=True,
            save_weights_only=False,
            mode='max',
            verbose=1
        )
        
        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1
        )
        
        # Learning rate reduction
        lr_scheduler = keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-7,
            verbose=1
        )
        
        # CSV logger
        csv_logger = keras.callbacks.CSVLogger(
            filename=os.path.join(save_path, f"{self.model_name}_training.log"),
            append=True
        )
        
        self.callbacks = [checkpoint_callback, early_stopping, lr_scheduler, csv_logger]
        return self.callbacks
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100,
              batch_size: int = 32,
              learning_rate: float = 0.001,
              save_path: str = "models/") -> keras.callbacks.History:
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            save_path: Path to save model and logs
            
        Returns:
            Training history
        """
        # Setup callbacks
        self.setup_callbacks(save_path)
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        # Train model
        print(f"Starting training for {epochs} epochs...")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {learning_rate}")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=self.class_weights,
            callbacks=self.callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on test set
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
        
        accuracy = accuracy_score(y_true_classes, y_pred_classes)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true_classes, y_pred_classes, average='weighted'
        )
        
        # Top-3 accuracy
        top3_accuracy = self._calculate_top_k_accuracy(y_test, y_pred, k=3)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'top_3_accuracy': top3_accuracy
        }
        
        return metrics
    
    def _calculate_top_k_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray, k: int = 3) -> float:
        """Calculate top-k accuracy"""
        top_k_pred = np.argsort(y_pred, axis=1)[:, -k:]
        y_true_classes = np.argmax(y_true, axis=1)
        
        correct = 0
        for i in range(len(y_true_classes)):
            if y_true_classes[i] in top_k_pred[i]:
                correct += 1
        
        return correct / len(y_true_classes)
    
    def plot_training_history(self, save_path: str = None) -> None:
        """Plot training history"""
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-3 Accuracy
        if 'top_3_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_3_accuracy'], label='Training Top-3 Accuracy')
            axes[1, 0].plot(self.history.history['val_top_3_accuracy'], label='Validation Top-3 Accuracy')
            axes[1, 0].set_title('Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning Rate
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(os.path.join(save_path, f"{self.model_name}_training_history.png"), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_training_results(self, metrics: Dict[str, float], save_path: str = "models/") -> None:
        """Save training results and configuration"""
        results = {
            'model_name': self.model_name,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'class_weights': self.class_weights,
            'label_encoder_classes': self.label_encoder.classes_.tolist()
        }
        
        with open(os.path.join(save_path, f"{self.model_name}_results.json"), 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Training results saved to {save_path}")
    
    def get_class_names(self) -> List[str]:
        """Get class names from label encoder"""
        return self.label_encoder.classes_.tolist()


# Training configuration
TRAINING_CONFIGS = {
    'fast': {
        'epochs': 20,
        'batch_size': 64,
        'learning_rate': 0.001,
        'augmentation_factor': 1
    },
    'standard': {
        'epochs': 50,
        'batch_size': 32,
        'learning_rate': 0.001,
        'augmentation_factor': 2
    },
    'thorough': {
        'epochs': 100,
        'batch_size': 16,
        'learning_rate': 0.0005,
        'augmentation_factor': 3
    }
}

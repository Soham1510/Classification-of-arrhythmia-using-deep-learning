"""
Deep Learning Models for ECG Arrhythmia Classification
CNN architectures for 2D spectral image classification
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from typing import Tuple, Dict, Any
import json


class ECGCNNModel:
    """CNN model for ECG arrhythmia classification from 2D spectral images"""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (64, 64, 1), 
                 num_classes: int = 12, model_name: str = "ECG_CNN"):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_name = model_name
        self.model = None
        self.history = None
        
    def build_basic_cnn(self) -> keras.Model:
        """Build a basic CNN architecture"""
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ], name=self.model_name)
        
        return model
    
    def build_resnet_like_cnn(self) -> keras.Model:
        """Build a ResNet-like CNN architecture with residual connections"""
        
        def residual_block(x, filters, kernel_size=3, stride=1):
            """Residual block with skip connection"""
            shortcut = x
            
            # First conv layer
            x = layers.Conv2D(filters, kernel_size, strides=stride, 
                             padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            
            # Second conv layer
            x = layers.Conv2D(filters, kernel_size, padding='same')(x)
            x = layers.BatchNormalization()(x)
            
            # Adjust shortcut if dimensions don't match
            if stride != 1 or shortcut.shape[-1] != filters:
                shortcut = layers.Conv2D(filters, 1, strides=stride, 
                                        padding='same')(shortcut)
                shortcut = layers.BatchNormalization()(shortcut)
            
            # Add skip connection
            x = layers.Add()([x, shortcut])
            x = layers.Activation('relu')(x)
            
            return x
        
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial convolution
        x = layers.Conv2D(64, 7, strides=2, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # Residual blocks
        x = residual_block(x, 64)
        x = residual_block(x, 64)
        
        x = residual_block(x, 128, stride=2)
        x = residual_block(x, 128)
        
        x = residual_block(x, 256, stride=2)
        x = residual_block(x, 256)
        
        x = residual_block(x, 512, stride=2)
        x = residual_block(x, 512)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs, name=f"{self.model_name}_ResNet")
        return model
    
    def build_attention_cnn(self) -> keras.Model:
        """Build CNN with attention mechanism"""
        
        def attention_block(x, filters):
            """Attention block for feature refinement"""
            # Channel attention
            avg_pool = layers.GlobalAveragePooling2D()(x)
            max_pool = layers.GlobalMaxPooling2D()(x)
            
            avg_pool = layers.Dense(filters // 8, activation='relu')(avg_pool)
            avg_pool = layers.Dense(filters, activation='sigmoid')(avg_pool)
            
            max_pool = layers.Dense(filters // 8, activation='relu')(max_pool)
            max_pool = layers.Dense(filters, activation='sigmoid')(max_pool)
            
            channel_attention = layers.Add()([avg_pool, max_pool])
            channel_attention = layers.Reshape((1, 1, filters))(channel_attention)
            
            # Apply channel attention
            x = layers.Multiply()([x, channel_attention])
            
            return x
        
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            
            # First block with attention
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Lambda(lambda x: attention_block(x, 32)),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second block with attention
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Lambda(lambda x: attention_block(x, 64)),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third block with attention
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Lambda(lambda x: attention_block(x, 128)),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth block with attention
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Lambda(lambda x: attention_block(x, 256)),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ], name=f"{self.model_name}_Attention")
        
        return model
    
    def build_ensemble_model(self) -> keras.Model:
        """Build ensemble model combining multiple architectures"""
        
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Branch 1: Basic CNN
        branch1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        branch1 = layers.BatchNormalization()(branch1)
        branch1 = layers.MaxPooling2D((2, 2))(branch1)
        branch1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(branch1)
        branch1 = layers.BatchNormalization()(branch1)
        branch1 = layers.GlobalAveragePooling2D()(branch1)
        
        # Branch 2: Deeper CNN
        branch2 = layers.Conv2D(64, (5, 5), activation='relu', padding='same')(inputs)
        branch2 = layers.BatchNormalization()(branch2)
        branch2 = layers.MaxPooling2D((2, 2))(branch2)
        branch2 = layers.Conv2D(128, (5, 5), activation='relu', padding='same')(branch2)
        branch2 = layers.BatchNormalization()(branch2)
        branch2 = layers.GlobalAveragePooling2D()(branch2)
        
        # Branch 3: Dilated CNN
        branch3 = layers.Conv2D(32, (3, 3), dilation_rate=2, activation='relu', padding='same')(inputs)
        branch3 = layers.BatchNormalization()(branch3)
        branch3 = layers.Conv2D(64, (3, 3), dilation_rate=2, activation='relu', padding='same')(branch3)
        branch3 = layers.BatchNormalization()(branch3)
        branch3 = layers.GlobalAveragePooling2D()(branch3)
        
        # Concatenate branches
        merged = layers.Concatenate()([branch1, branch2, branch3])
        
        # Dense layers
        merged = layers.Dense(512, activation='relu')(merged)
        merged = layers.BatchNormalization()(merged)
        merged = layers.Dropout(0.5)(merged)
        merged = layers.Dense(256, activation='relu')(merged)
        merged = layers.Dropout(0.3)(merged)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(merged)
        
        model = keras.Model(inputs, outputs, name=f"{self.model_name}_Ensemble")
        return model
    
    def compile_model(self, model: keras.Model, 
                     learning_rate: float = 0.001,
                     optimizer: str = 'adam') -> keras.Model:
        """Compile the model with optimizer and loss function"""
        
        if optimizer.lower() == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer.lower() == 'sgd':
            opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer.lower() == 'rmsprop':
            opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=opt,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        return model
    
    def get_model_summary(self, model: keras.Model) -> str:
        """Get model summary as string"""
        import io
        import sys
        
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        model.summary()
        sys.stdout = old_stdout
        
        return buffer.getvalue()
    
    def save_model(self, model: keras.Model, filepath: str):
        """Save model to file"""
        model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> keras.Model:
        """Load model from file"""
        model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return model


class ModelFactory:
    """Factory class for creating different model architectures"""
    
    @staticmethod
    def create_model(model_type: str, 
                    input_shape: Tuple[int, int, int] = (64, 64, 1),
                    num_classes: int = 12) -> keras.Model:
        """
        Create model based on type
        
        Args:
            model_type: Type of model ('basic', 'resnet', 'attention', 'ensemble')
            input_shape: Input shape for the model
            num_classes: Number of output classes
            
        Returns:
            Compiled Keras model
        """
        factory = ECGCNNModel(input_shape, num_classes)
        
        if model_type == 'basic':
            model = factory.build_basic_cnn()
        elif model_type == 'resnet':
            model = factory.build_resnet_like_cnn()
        elif model_type == 'attention':
            model = factory.build_attention_cnn()
        elif model_type == 'ensemble':
            model = factory.build_ensemble_model()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return factory.compile_model(model)
    
    @staticmethod
    def get_available_models() -> list:
        """Get list of available model types"""
        return ['basic', 'resnet', 'attention', 'ensemble']


# Custom metrics for ECG classification
class TopKAccuracy(keras.metrics.Metric):
    """Custom metric for top-k accuracy"""
    
    def __init__(self, k=3, name='top_k_accuracy', **kwargs):
        super(TopKAccuracy, self).__init__(name=name, **kwargs)
        self.k = k
        self.correct = self.add_weight(name='correct', initializer='zeros')
        self.total = self.add_weight(name='total', initializer='zeros')
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred_top_k = tf.nn.top_k(y_pred, k=self.k).indices
        y_true_reshaped = tf.reshape(y_true, [-1, 1])
        y_true_reshaped = tf.cast(y_true_reshaped, tf.int32)
        
        matches = tf.reduce_any(tf.equal(y_pred_top_k, y_true_reshaped), axis=1)
        matches = tf.cast(matches, tf.float32)
        
        if sample_weight is not None:
            matches = matches * sample_weight
        
        self.correct.assign_add(tf.reduce_sum(matches))
        self.total.assign_add(tf.cast(tf.shape(y_true)[0], tf.float32))
    
    def result(self):
        return self.correct / self.total
    
    def reset_state(self):
        self.correct.assign(0)
        self.total.assign(0)


# Model configuration
MODEL_CONFIGS = {
    'basic': {
        'name': 'Basic CNN',
        'description': 'Simple CNN with 4 convolutional blocks',
        'complexity': 'Low',
        'training_time': 'Fast'
    },
    'resnet': {
        'name': 'ResNet-like CNN',
        'description': 'CNN with residual connections for better gradient flow',
        'complexity': 'Medium',
        'training_time': 'Medium'
    },
    'attention': {
        'name': 'Attention CNN',
        'description': 'CNN with attention mechanism for feature refinement',
        'complexity': 'High',
        'training_time': 'Slow'
    },
    'ensemble': {
        'name': 'Ensemble CNN',
        'description': 'Multiple CNN branches combined for robust predictions',
        'complexity': 'High',
        'training_time': 'Slow'
    }
}

"""
Example Usage Script for ECG Arrhythmia Classification System
Demonstrates how to use the system for ECG analysis and arrhythmia classification
"""

import numpy as np
import matplotlib.pyplot as plt
from utils.ecg_processing import ECGProcessor, create_synthetic_ecg_data
from models.cnn_models import ModelFactory
from models.training_pipeline import TrainingPipeline
from models.evaluation import ModelEvaluator
from data.data_loader import ECGDataLoader
from visualization.ecg_plots import ECGVisualizer
import warnings
warnings.filterwarnings('ignore')


def example_1_basic_ecg_processing():
    """Example 1: Basic ECG signal processing"""
    print("=" * 60)
    print("Example 1: Basic ECG Signal Processing")
    print("=" * 60)
    
    # Create sample ECG data
    ecg_signals, labels = create_synthetic_ecg_data(n_samples=10, duration=10.0)
    
    # Initialize ECG processor
    processor = ECGProcessor(sampling_rate=360)
    
    # Process first signal
    signal = ecg_signals[0]
    label = labels[0]
    
    print(f"Processing ECG signal with label: {label}")
    print(f"Original signal length: {len(signal)} samples")
    
    # Preprocess signal
    processed_signal = processor.preprocess_ecg(signal, apply_filter=True, normalize=True)
    print(f"Processed signal length: {len(processed_signal)} samples")
    
    # Detect R-peaks
    r_peaks = processor.detect_r_peaks(processed_signal)
    print(f"Detected {len(r_peaks)} R-peaks")
    
    # Calculate heart rate
    if len(r_peaks) > 1:
        rr_intervals = np.diff(r_peaks) / processor.sampling_rate * 1000  # in ms
        heart_rate = 60000 / np.mean(rr_intervals)  # BPM
        print(f"Average heart rate: {heart_rate:.1f} BPM")
    
    # Extract features
    features = processor.extract_features(processed_signal)
    print(f"Extracted {len(features)} features")
    print("Sample features:")
    for key, value in list(features.items())[:5]:
        print(f"  {key}: {value:.3f}")
    
    # Generate spectral image
    spectral_image = processor.generate_spectral_image(processed_signal, method='stft', image_size=(64, 64))
    print(f"Generated spectral image with shape: {spectral_image.shape}")
    
    print("✓ Basic ECG processing completed successfully!")
    return processed_signal, r_peaks, spectral_image


def example_2_model_training():
    """Example 2: Model training and evaluation"""
    print("\n" + "=" * 60)
    print("Example 2: Model Training and Evaluation")
    print("=" * 60)
    
    # Generate training data
    print("Generating training data...")
    ecg_signals, labels = create_synthetic_ecg_data(n_samples=200, duration=10.0)
    
    # Process signals to spectral images
    processor = ECGProcessor(sampling_rate=360)
    spectral_images = []
    
    print("Converting signals to spectral images...")
    for i, signal in enumerate(ecg_signals):
        if i % 50 == 0:
            print(f"  Processing signal {i+1}/{len(ecg_signals)}")
        
        processed = processor.preprocess_ecg(signal)
        spectral_img = processor.generate_spectral_image(processed, image_size=(64, 64))
        spectral_images.append(spectral_img)
    
    X = np.array(spectral_images).reshape(-1, 64, 64, 1)
    y = labels
    
    print(f"Training data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Create and train model
    print("Creating model...")
    model = ModelFactory.create_model('basic', input_shape=(64, 64, 1), num_classes=12)
    
    print("Setting up training pipeline...")
    pipeline = TrainingPipeline(model, 'ECG_Basic_Model')
    
    # Prepare data
    print("Preparing training data...")
    X_train, y_train, X_val, y_val, X_test, y_test = pipeline.prepare_data(
        X, y, test_size=0.2, val_size=0.2, augment_data=True
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    print("Training model...")
    history = pipeline.train(
        X_train, y_train, X_val, y_val,
        epochs=10,  # Reduced for demo
        batch_size=16,
        learning_rate=0.001
    )
    
    # Evaluate model
    print("Evaluating model...")
    metrics = pipeline.evaluate(X_test, y_test)
    
    print("Model Performance:")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall: {metrics['recall']:.3f}")
    print(f"  F1-Score: {metrics['f1_score']:.3f}")
    print(f"  Top-3 Accuracy: {metrics['top_3_accuracy']:.3f}")
    
    print("✓ Model training and evaluation completed successfully!")
    return model, metrics, history


def example_3_model_comparison():
    """Example 3: Model comparison"""
    print("\n" + "=" * 60)
    print("Example 3: Model Comparison")
    print("=" * 60)
    
    # Generate data
    ecg_signals, labels = create_synthetic_ecg_data(n_samples=100, duration=10.0)
    
    # Process signals
    processor = ECGProcessor(sampling_rate=360)
    spectral_images = []
    
    for signal in ecg_signals:
        processed = processor.preprocess_ecg(signal)
        spectral_img = processor.generate_spectral_image(processed, image_size=(64, 64))
        spectral_images.append(spectral_img)
    
    X = np.array(spectral_images).reshape(-1, 64, 64, 1)
    y = labels
    
    # Compare different models
    model_types = ['basic', 'resnet', 'attention']
    comparison_results = {}
    
    for model_type in model_types:
        print(f"Training {model_type} model...")
        
        # Create model
        model = ModelFactory.create_model(model_type, input_shape=(64, 64, 1), num_classes=12)
        pipeline = TrainingPipeline(model, f'ECG_{model_type}')
        
        # Prepare data
        X_train, y_train, X_val, y_val, X_test, y_test = pipeline.prepare_data(
            X, y, test_size=0.3, val_size=0.2, augment_data=True
        )
        
        # Train model (reduced epochs for demo)
        history = pipeline.train(
            X_train, y_train, X_val, y_val,
            epochs=5,  # Very reduced for demo
            batch_size=16,
            learning_rate=0.001
        )
        
        # Evaluate model
        metrics = pipeline.evaluate(X_test, y_test)
        comparison_results[model_type] = metrics
        
        print(f"  {model_type} accuracy: {metrics['accuracy']:.3f}")
    
    # Display comparison results
    print("\nModel Comparison Results:")
    print("-" * 40)
    for model_type, metrics in comparison_results.items():
        print(f"{model_type.upper()}:")
        print(f"  Accuracy: {metrics['accuracy']:.3f}")
        print(f"  F1-Score: {metrics['f1_score']:.3f}")
        print(f"  Top-3 Accuracy: {metrics['top_3_accuracy']:.3f}")
        print()
    
    # Find best model
    best_model = max(comparison_results.keys(), 
                    key=lambda x: comparison_results[x]['accuracy'])
    print(f"Best performing model: {best_model.upper()}")
    print(f"Best accuracy: {comparison_results[best_model]['accuracy']:.3f}")
    
    print("✓ Model comparison completed successfully!")
    return comparison_results


def example_4_batch_analysis():
    """Example 4: Batch analysis of multiple ECG signals"""
    print("\n" + "=" * 60)
    print("Example 4: Batch Analysis")
    print("=" * 60)
    
    # Generate test data
    ecg_signals, labels = create_synthetic_ecg_data(n_samples=50, duration=10.0)
    
    # Train a quick model for prediction
    print("Training model for batch analysis...")
    processor = ECGProcessor(sampling_rate=360)
    
    # Process a subset for training
    train_signals = ecg_signals[:30]
    train_labels = labels[:30]
    
    spectral_images = []
    for signal in train_signals:
        processed = processor.preprocess_ecg(signal)
        spectral_img = processor.generate_spectral_image(processed, image_size=(64, 64))
        spectral_images.append(spectral_img)
    
    X_train = np.array(spectral_images).reshape(-1, 64, 64, 1)
    
    # Quick model training
    model = ModelFactory.create_model('basic', input_shape=(64, 64, 1), num_classes=12)
    pipeline = TrainingPipeline(model, 'ECG_Batch_Model')
    
    X_train_proc, y_train_proc, X_val_proc, y_val_proc, X_test_proc, y_test_proc = pipeline.prepare_data(
        X_train, train_labels, test_size=0.2, val_size=0.2, augment_data=False
    )
    
    # Train quickly
    history = pipeline.train(
        X_train_proc, y_train_proc, X_val_proc, y_val_proc,
        epochs=3, batch_size=8, learning_rate=0.001
    )
    
    # Batch analysis
    print("Performing batch analysis...")
    test_signals = ecg_signals[30:]
    test_labels = labels[30:]
    
    predictions = []
    confidences = []
    
    for i, signal in enumerate(test_signals):
        # Process signal
        processed = processor.preprocess_ecg(signal)
        spectral_img = processor.generate_spectral_image(processed, image_size=(64, 64))
        X_pred = spectral_img.reshape(1, 64, 64, 1)
        
        # Make prediction
        pred_proba = model.predict(X_pred, verbose=0)
        pred_class = np.argmax(pred_proba)
        confidence = np.max(pred_proba)
        
        predictions.append(pred_class)
        confidences.append(confidence)
    
    # Calculate batch metrics
    evaluator = ModelEvaluator()
    correct = 0
    for i, (true_label, pred_class) in enumerate(zip(test_labels, predictions)):
        if true_label == evaluator.class_names[pred_class]:
            correct += 1
    
    batch_accuracy = correct / len(predictions)
    avg_confidence = np.mean(confidences)
    
    print(f"Batch Analysis Results:")
    print(f"  Samples analyzed: {len(predictions)}")
    print(f"  Batch accuracy: {batch_accuracy:.3f}")
    print(f"  Average confidence: {avg_confidence:.3f}")
    print(f"  Correct predictions: {correct}/{len(predictions)}")
    
    # Show some predictions
    print("\nSample Predictions:")
    print("-" * 30)
    for i in range(min(10, len(predictions))):
        true_label = test_labels[i]
        pred_label = evaluator.class_names[predictions[i]]
        confidence = confidences[i]
        correct_str = "✓" if true_label == pred_label else "✗"
        print(f"  {i+1:2d}. True: {true_label:12s} | Pred: {pred_label:12s} | Conf: {confidence:.3f} {correct_str}")
    
    print("✓ Batch analysis completed successfully!")
    return batch_accuracy, avg_confidence


def example_5_visualization():
    """Example 5: ECG visualization and analysis"""
    print("\n" + "=" * 60)
    print("Example 5: ECG Visualization and Analysis")
    print("=" * 60)
    
    # Generate sample data
    ecg_signals, labels = create_synthetic_ecg_data(n_samples=5, duration=10.0)
    
    # Initialize visualizer
    visualizer = ECGVisualizer(sampling_rate=360)
    processor = ECGProcessor(sampling_rate=360)
    
    # Process signals
    processed_signals = []
    r_peaks_list = []
    spectral_images = []
    
    for signal in ecg_signals:
        processed = processor.preprocess_ecg(signal)
        r_peaks = processor.detect_r_peaks(processed)
        spectral_img = processor.generate_spectral_image(processed, image_size=(64, 64))
        
        processed_signals.append(processed)
        r_peaks_list.append(r_peaks)
        spectral_images.append(spectral_img)
    
    print("Generated visualizations for 5 ECG signals:")
    
    # Create visualizations
    for i in range(len(ecg_signals)):
        print(f"\nSignal {i+1} - Label: {labels[i]}")
        
        # ECG signal plot
        fig1 = visualizer.plot_ecg_signal(processed_signals[i], f"ECG Signal {i+1}", r_peaks_list[i])
        plt.savefig(f'ecg_signal_{i+1}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Spectral image plot
        fig2 = visualizer.plot_spectral_image(spectral_images[i], f"Spectral Image {i+1}")
        plt.savefig(f'spectral_image_{i+1}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Frequency spectrum
        fig3 = visualizer.plot_frequency_spectrum(processed_signals[i], f"Frequency Spectrum {i+1}")
        plt.savefig(f'frequency_spectrum_{i+1}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved ECG signal plot: ecg_signal_{i+1}.png")
        print(f"  ✓ Saved spectral image: spectral_image_{i+1}.png")
        print(f"  ✓ Saved frequency spectrum: frequency_spectrum_{i+1}.png")
    
    # Heart rate variability analysis
    print("\nHeart Rate Variability Analysis:")
    for i, r_peaks in enumerate(r_peaks_list):
        if len(r_peaks) > 1:
            rr_intervals = np.diff(r_peaks) / 360 * 1000  # in ms
            mean_rr = np.mean(rr_intervals)
            std_rr = np.std(rr_intervals)
            rmssd = np.sqrt(np.mean(np.diff(rr_intervals)**2))
            
            print(f"  Signal {i+1}:")
            print(f"    Mean RR: {mean_rr:.1f} ms")
            print(f"    RR Std: {std_rr:.1f} ms")
            print(f"    RMSSD: {rmssd:.1f} ms")
    
    print("✓ Visualization and analysis completed successfully!")
    print("✓ Generated image files saved in current directory")


def main():
    """Run all examples"""
    print("ECG Arrhythmia Classification System - Example Usage")
    print("=" * 60)
    print("This script demonstrates the key features of the system.")
    print("Running examples...\n")
    
    try:
        # Run examples
        example_1_basic_ecg_processing()
        example_2_model_training()
        example_3_model_comparison()
        example_4_batch_analysis()
        example_5_visualization()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Run 'streamlit run app.py' to launch the interactive web interface")
        print("2. Explore the 12 different interfaces for comprehensive ECG analysis")
        print("3. Use your own ECG data by modifying the data loading functions")
        print("4. Experiment with different model architectures and training configurations")
        
    except Exception as e:
        print(f"\nError running examples: {str(e)}")
        print("Please check your installation and dependencies.")


if __name__ == "__main__":
    main()

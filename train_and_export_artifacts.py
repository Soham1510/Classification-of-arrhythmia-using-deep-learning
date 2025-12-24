"""
Train a small demo CNN on synthetic ECG spectrograms and export artifacts
required by the simplified Streamlit app:

 - ecg_arrhythmia_classifier.h5
 - label_encoder.pkl
 - normalize_value.pkl
 - training_info.pkl (optional, for extra UI info)

Usage (Windows cmd/Anaconda Prompt):
  conda activate ecg-ai   (or .\.venv\Scripts\activate)
  python train_and_export_artifacts.py
"""

import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import pywt
import cv2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical


def generate_ecg(signal_type: str, duration_s: float = 2.5, fs: int = 360, noise_std: float = 0.05) -> np.ndarray:
    n = int(duration_s * fs)
    t = np.linspace(0, duration_s, n, endpoint=False)

    base = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 8.0 * t)

    if signal_type == 'Normal':
        sig = base
    elif signal_type == 'PVC':
        sig = base.copy()
        center = int(0.48 * n)
        width = int(0.03 * n)
        window = np.arange(-width, width)
        spike = 0.9 * np.exp(-((window / (0.2 * width)) ** 2))
        lo = max(center - width, 0)
        hi = min(center + width, n)
        seg = spike[: hi - lo]
        sig[lo:hi] += seg
    elif signal_type == 'LBBB':
        sig = np.sin(2 * np.pi * 0.8 * t) + 0.5 * np.sin(2 * np.pi * 6.0 * t)
    elif signal_type == 'RBBB':
        sig = np.sin(2 * np.pi * 1.0 * t) + 0.4 * np.sin(2 * np.pi * 12.0 * t)
    elif signal_type == 'APC':
        sig = np.sin(2 * np.pi * 1.5 * t) + 0.2 * np.sin(2 * np.pi * 10.0 * t)
    else:
        raise ValueError(signal_type)

    sig = sig + np.random.normal(0.0, noise_std, size=sig.shape)
    return sig.astype(np.float32)


def to_cwt_spectrogram(signal: np.ndarray) -> np.ndarray:
    scales = np.arange(1, 128)
    coeffs, _ = pywt.cwt(signal, scales=scales, wavelet='morl')
    mag = np.abs(coeffs)
    img = cv2.resize(mag, (128, 128))
    return img.astype(np.float32)


def build_cnn(input_shape=(128, 128, 1), num_classes=5) -> models.Model:
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main():
    classes = ['Normal', 'PVC', 'LBBB', 'RBBB', 'APC']
    n_per_class = 400  # total ~2000 samples; adjust if training is slow

    signals = []
    labels = []
    for c in classes:
        for _ in range(n_per_class):
            sig = generate_ecg(c)
            signals.append(sig)
            labels.append(c)

    signals = np.array(signals)
    labels = np.array(labels)

    # Convert to spectrograms
    specs = []
    for s in signals:
        specs.append(to_cwt_spectrogram(s))
    specs = np.array(specs)  # (N, 128, 128)

    # Normalize value: max over whole training set
    normalize_value = float(np.max(specs) + 1e-8)
    X = (specs / normalize_value)[..., np.newaxis]

    le = LabelEncoder()
    y_int = le.fit_transform(labels)
    y = to_categorical(y_int, num_classes=len(classes))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y_int
    )

    model = build_cnn(input_shape=(128, 128, 1), num_classes=len(classes))
    model.summary()

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=5,            # keep small for demo
        batch_size=32,
        verbose=1
    )

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)

    # Save artifacts
    model.save('ecg_arrhythmia_classifier.h5')
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    with open('normalize_value.pkl', 'wb') as f:
        pickle.dump(normalize_value, f)

    # Optional info for UI
    training_info = {
        'model_accuracy': float(acc),
        'num_classes': len(classes),
        'class_names': classes,
        'input_shape': [128, 128, 1],
        'total_samples': int(len(X)),
        'training_samples': int(len(X_train)),
        'test_samples': int(len(X_test)),
        'epochs_trained': 5,
        'model_parameters': int(model.count_params()),
        'trained_on': datetime.now().isoformat()
    }
    with open('training_info.pkl', 'wb') as f:
        pickle.dump(training_info, f)

    print('Artifacts saved:')
    print(' - ecg_arrhythmia_classifier.h5')
    print(' - label_encoder.pkl')
    print(' - normalize_value.pkl')
    print(' - training_info.pkl')
    print(f"Validation accuracy: {acc:.4f}")


if __name__ == '__main__':
    main()



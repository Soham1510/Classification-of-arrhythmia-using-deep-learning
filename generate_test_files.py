"""
Generate synthetic ECG test CSV files for the Streamlit app.

Usage (Windows cmd/Anaconda Prompt):
  - conda activate ecg-ai  (or .\.venv\Scripts\activate)
  - python generate_test_files.py

It will create 'test_samples/' with 5 CSVs:
  - normal.csv, pvc.csv, lbbb.csv, rbbb.csv, apc.csv

Each file contains a single column of ECG amplitude values.
"""

import os
import numpy as np
import pandas as pd


def make_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def generate_ecg(signal_type: str, duration_s: float = 2.5, fs: int = 360, noise_std: float = 0.05) -> np.ndarray:
    """
    Generate a simple synthetic ECG-like beat segment for demo/testing.

    signal_type: one of ['normal','pvc','lbbb','rbbb','apc']
    duration_s:  total seconds of the segment (app will pad/trim as needed)
    fs:          sampling frequency
    noise_std:   gaussian noise std added to the signal
    """
    n = int(duration_s * fs)
    t = np.linspace(0, duration_s, n, endpoint=False)

    # Base sinus rhythm (not physiologically precise; good enough for testing plumbing)
    base = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 8.0 * t)

    if signal_type == 'normal':
        sig = base

    elif signal_type == 'pvc':
        sig = base.copy()
        # Add a premature spike
        center = int(0.48 * n)
        width = int(0.03 * n)
        window = np.arange(-width, width)
        spike = 0.9 * np.exp(-((window / (0.2 * width)) ** 2))
        lo = max(center - width, 0)
        hi = min(center + width, n)
        seg = spike[: hi - lo]
        sig[lo:hi] += seg

    elif signal_type == 'lbbb':
        # Wider QRS-like shape via lower frequency component
        sig = np.sin(2 * np.pi * 0.8 * t) + 0.5 * np.sin(2 * np.pi * 6.0 * t)

    elif signal_type == 'rbbb':
        # Split QRS-like morphology using two close components
        sig = np.sin(2 * np.pi * 1.0 * t) + 0.4 * np.sin(2 * np.pi * 12.0 * t)

    elif signal_type == 'apc':
        # Early atrial activation (slightly higher base freq)
        sig = np.sin(2 * np.pi * 1.5 * t) + 0.2 * np.sin(2 * np.pi * 10.0 * t)

    else:
        raise ValueError(f"Unknown signal_type: {signal_type}")

    # Add small gaussian noise
    sig = sig + np.random.normal(0.0, noise_std, size=sig.shape)
    return sig.astype(np.float32)


def save_csv(signal: np.ndarray, path: str) -> None:
    # App expects one numeric column
    df = pd.DataFrame({'ECG_Signal': signal})
    df.to_csv(path, index=False)


def main() -> None:
    out_dir = os.path.join('test_samples')
    make_dir(out_dir)

    specs = [
        ('normal', 'normal.csv'),
        ('pvc', 'pvc.csv'),
        ('lbbb', 'lbbb.csv'),
        ('rbbb', 'rbbb.csv'),
        ('apc', 'apc.csv'),
    ]

    for sig_type, fname in specs:
        sig = generate_ecg(sig_type)
        save_csv(sig, os.path.join(out_dir, fname))

    print(f"Created {len(specs)} test files in '{out_dir}'")
    for _, fname in specs:
        print(f" - {fname}")


if __name__ == '__main__':
    main()



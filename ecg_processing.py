"""
ECG Signal Processing Utilities
Functions for preprocessing ECG signals and generating 2D spectral images
"""

import numpy as np
import scipy.signal as signal
from scipy import stats
import librosa
import pywt
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class ECGProcessor:
    """ECG signal processing class for arrhythmia classification"""
    
    def __init__(self, sampling_rate: int = 360):
        self.sampling_rate = sampling_rate
        self.scaler = StandardScaler()
        
    def preprocess_ecg(self, ecg_signal: np.ndarray, 
                      apply_filter: bool = True,
                      normalize: bool = True) -> np.ndarray:
        """
        Preprocess ECG signal with filtering and normalization
        
        Args:
            ecg_signal: Raw ECG signal
            apply_filter: Whether to apply bandpass filter
            normalize: Whether to normalize the signal
            
        Returns:
            Preprocessed ECG signal
        """
        processed_signal = ecg_signal.copy()
        
        if apply_filter:
            # Remove baseline drift and high-frequency noise
            processed_signal = self._remove_baseline_drift(processed_signal)
            processed_signal = self._apply_bandpass_filter(processed_signal)
            
        if normalize:
            processed_signal = self._normalize_signal(processed_signal)
            
        return processed_signal
    
    def _remove_baseline_drift(self, signal_data: np.ndarray) -> np.ndarray:
        """Remove baseline drift using high-pass filter"""
        # High-pass filter to remove baseline drift
        nyquist = self.sampling_rate / 2
        low_cutoff = 0.5 / nyquist
        b, a = signal.butter(4, low_cutoff, btype='high')
        return signal.filtfilt(b, a, signal_data)
    
    def _apply_bandpass_filter(self, signal_data: np.ndarray) -> np.ndarray:
        """Apply bandpass filter (0.5-40 Hz)"""
        nyquist = self.sampling_rate / 2
        low_cutoff = 0.5 / nyquist
        high_cutoff = 40 / nyquist
        b, a = signal.butter(4, [low_cutoff, high_cutoff], btype='band')
        return signal.filtfilt(b, a, signal_data)
    
    def _normalize_signal(self, signal_data: np.ndarray) -> np.ndarray:
        """Normalize signal to zero mean and unit variance"""
        return (signal_data - np.mean(signal_data)) / np.std(signal_data)
    
    def detect_r_peaks(self, ecg_signal: np.ndarray) -> np.ndarray:
        """
        Detect R-peaks in ECG signal using Pan-Tompkins algorithm
        
        Args:
            ecg_signal: Preprocessed ECG signal
            
        Returns:
            Array of R-peak indices
        """
        # Pan-Tompkins algorithm for R-peak detection
        # Derivative
        derivative = np.diff(ecg_signal)
        
        # Squaring
        squared = derivative ** 2
        
        # Moving window integration
        window_size = int(0.15 * self.sampling_rate)  # 150ms window
        integrated = np.convolve(squared, np.ones(window_size), mode='same')
        
        # Find peaks
        peaks, _ = signal.find_peaks(integrated, 
                                   distance=int(0.2 * self.sampling_rate),
                                   height=np.mean(integrated) + 2 * np.std(integrated))
        
        return peaks
    
    def segment_heartbeats(self, ecg_signal: np.ndarray, 
                          r_peaks: np.ndarray,
                          segment_length: int = 256) -> List[np.ndarray]:
        """
        Segment ECG signal into individual heartbeats
        
        Args:
            ecg_signal: ECG signal
            r_peaks: R-peak locations
            segment_length: Length of each heartbeat segment
            
        Returns:
            List of heartbeat segments
        """
        heartbeats = []
        half_length = segment_length // 2
        
        for r_peak in r_peaks:
            start_idx = max(0, r_peak - half_length)
            end_idx = min(len(ecg_signal), r_peak + half_length)
            
            if end_idx - start_idx == segment_length:
                heartbeats.append(ecg_signal[start_idx:end_idx])
        
        return heartbeats
    
    def generate_spectral_image(self, heartbeat: np.ndarray, 
                               method: str = 'stft',
                               image_size: Tuple[int, int] = (64, 64)) -> np.ndarray:
        """
        Generate 2D spectral image from 1D heartbeat signal
        
        Args:
            heartbeat: 1D heartbeat signal
            method: Method for spectral analysis ('stft', 'cwt', 'mel')
            image_size: Size of output image (height, width)
            
        Returns:
            2D spectral image
        """
        if method == 'stft':
            return self._stft_to_image(heartbeat, image_size)
        elif method == 'cwt':
            return self._cwt_to_image(heartbeat, image_size)
        elif method == 'mel':
            return self._mel_spectrogram_to_image(heartbeat, image_size)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _stft_to_image(self, signal_data: np.ndarray, 
                      image_size: Tuple[int, int]) -> np.ndarray:
        """Convert STFT to 2D image"""
        # Compute STFT
        f, t, Zxx = signal.stft(signal_data, 
                               fs=self.sampling_rate,
                               nperseg=64,
                               noverlap=32)
        
        # Convert to magnitude
        magnitude = np.abs(Zxx)
        
        # Resize to target image size
        from scipy.ndimage import zoom
        zoom_factors = (image_size[0] / magnitude.shape[0], 
                       image_size[1] / magnitude.shape[1])
        resized = zoom(magnitude, zoom_factors, order=1)
        
        # Normalize to 0-1 range
        resized = (resized - np.min(resized)) / (np.max(resized) - np.min(resized))
        
        return resized
    
    def _cwt_to_image(self, signal_data: np.ndarray, 
                     image_size: Tuple[int, int]) -> np.ndarray:
        """Convert Continuous Wavelet Transform to 2D image"""
        # Define scales for CWT
        scales = np.arange(1, 65)
        
        # Compute CWT
        coefficients, frequencies = pywt.cwt(signal_data, scales, 'morl')
        
        # Convert to magnitude
        magnitude = np.abs(coefficients)
        
        # Resize to target image size
        from scipy.ndimage import zoom
        zoom_factors = (image_size[0] / magnitude.shape[0], 
                       image_size[1] / magnitude.shape[1])
        resized = zoom(magnitude, zoom_factors, order=1)
        
        # Normalize to 0-1 range
        resized = (resized - np.min(resized)) / (np.max(resized) - np.min(resized))
        
        return resized
    
    def _mel_spectrogram_to_image(self, signal_data: np.ndarray, 
                                 image_size: Tuple[int, int]) -> np.ndarray:
        """Convert Mel spectrogram to 2D image"""
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=signal_data, 
                                                sr=self.sampling_rate,
                                                n_mels=image_size[0],
                                                n_fft=1024,
                                                hop_length=256)
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Resize to target image size
        from scipy.ndimage import zoom
        zoom_factors = (1, image_size[1] / mel_spec_db.shape[1])
        resized = zoom(mel_spec_db, zoom_factors, order=1)
        
        # Normalize to 0-1 range
        resized = (resized - np.min(resized)) / (np.max(resized) - np.min(resized))
        
        return resized
    
    def extract_features(self, ecg_signal: np.ndarray) -> dict:
        """
        Extract statistical and morphological features from ECG signal
        
        Args:
            ecg_signal: ECG signal
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Statistical features
        features['mean'] = np.mean(ecg_signal)
        features['std'] = np.std(ecg_signal)
        features['var'] = np.var(ecg_signal)
        features['skewness'] = stats.skew(ecg_signal)
        features['kurtosis'] = stats.kurtosis(ecg_signal)
        features['rms'] = np.sqrt(np.mean(ecg_signal**2))
        
        # Frequency domain features
        fft = np.fft.fft(ecg_signal)
        freqs = np.fft.fftfreq(len(ecg_signal), 1/self.sampling_rate)
        
        # Power spectral density
        psd = np.abs(fft)**2
        features['spectral_centroid'] = np.sum(freqs[:len(freqs)//2] * psd[:len(psd)//2]) / np.sum(psd[:len(psd)//2])
        features['spectral_bandwidth'] = np.sqrt(np.sum(((freqs[:len(freqs)//2] - features['spectral_centroid'])**2) * psd[:len(psd)//2]) / np.sum(psd[:len(psd)//2]))
        
        # Heart rate variability features
        r_peaks = self.detect_r_peaks(ecg_signal)
        if len(r_peaks) > 1:
            rr_intervals = np.diff(r_peaks) / self.sampling_rate * 1000  # in ms
            features['mean_rr'] = np.mean(rr_intervals)
            features['std_rr'] = np.std(rr_intervals)
            features['rmssd'] = np.sqrt(np.mean(np.diff(rr_intervals)**2))
        else:
            features['mean_rr'] = 0
            features['std_rr'] = 0
            features['rmssd'] = 0
        
        return features


def create_synthetic_ecg_data(n_samples: int = 1000, 
                             sampling_rate: int = 360,
                             duration: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic ECG data for demonstration purposes
    
    Args:
        n_samples: Number of ECG samples to generate
        sampling_rate: Sampling rate in Hz
        duration: Duration of each ECG recording in seconds
        
    Returns:
        Tuple of (ecg_signals, labels)
    """
    ecg_signals = []
    labels = []
    
    arrhythmia_types = [
        'Normal', 'AFib', 'AFlutter', 'PVC', 'VT', 'SVT',
        'First_AVB', 'Second_AVB', 'Third_AVB', 'BBB', 'ST_T', 'Other'
    ]
    
    for i in range(n_samples):
        # Generate base ECG signal
        t = np.linspace(0, duration, int(sampling_rate * duration))
        
        # Add different arrhythmia patterns
        arrhythmia_type = np.random.choice(arrhythmia_types)
        
        if arrhythmia_type == 'Normal':
            # Normal sinus rhythm
            ecg = np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))
        elif arrhythmia_type == 'AFib':
            # Atrial fibrillation - irregular rhythm
            ecg = np.sin(2 * np.pi * 1.5 * t + np.random.randn() * 0.5) + 0.2 * np.random.randn(len(t))
        elif arrhythmia_type == 'PVC':
            # Premature ventricular contractions
            ecg = np.sin(2 * np.pi * 1.2 * t)
            # Add PVC beats
            pvc_indices = np.random.choice(len(t), size=3, replace=False)
            for idx in pvc_indices:
                ecg[idx:idx+10] += 2 * np.sin(2 * np.pi * 0.8 * t[idx:idx+10])
        else:
            # Other arrhythmias with variations
            ecg = np.sin(2 * np.pi * (1.0 + np.random.randn() * 0.3) * t) + 0.15 * np.random.randn(len(t))
        
        # Add noise
        ecg += 0.05 * np.random.randn(len(t))
        
        ecg_signals.append(ecg)
        labels.append(arrhythmia_type)
    
    return np.array(ecg_signals), np.array(labels)

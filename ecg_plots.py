"""
ECG Visualization Tools
Interactive plots and visualizations for ECG analysis and model results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional
import streamlit as st
from scipy import signal
import warnings
warnings.filterwarnings('ignore')


class ECGVisualizer:
    """Comprehensive ECG visualization tools"""
    
    def __init__(self, sampling_rate: int = 360):
        self.sampling_rate = sampling_rate
        self.colors = px.colors.qualitative.Set3
        
    def plot_ecg_signal(self, ecg_signal: np.ndarray, 
                       title: str = "ECG Signal",
                       r_peaks: np.ndarray = None,
                       duration: float = None,
                       figsize: Tuple[int, int] = (15, 6)) -> plt.Figure:
        """
        Plot ECG signal with optional R-peak annotations
        
        Args:
            ecg_signal: ECG signal data
            title: Plot title
            r_peaks: R-peak locations (optional)
            duration: Duration in seconds (optional)
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create time axis
        if duration is None:
            duration = len(ecg_signal) / self.sampling_rate
        time = np.linspace(0, duration, len(ecg_signal))
        
        # Plot ECG signal
        ax.plot(time, ecg_signal, 'b-', linewidth=1, alpha=0.8)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude (mV)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Plot R-peaks if provided
        if r_peaks is not None:
            r_peak_times = r_peaks / self.sampling_rate
            r_peak_values = ecg_signal[r_peaks]
            ax.scatter(r_peak_times, r_peak_values, color='red', s=50, 
                      zorder=5, label=f'R-peaks ({len(r_peaks)})')
            ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_ecg_interactive(self, ecg_signal: np.ndarray,
                           title: str = "ECG Signal",
                           r_peaks: np.ndarray = None,
                           duration: float = None) -> go.Figure:
        """
        Create interactive ECG plot using Plotly
        
        Args:
            ecg_signal: ECG signal data
            title: Plot title
            r_peaks: R-peak locations (optional)
            duration: Duration in seconds (optional)
            
        Returns:
            Plotly figure
        """
        # Create time axis
        if duration is None:
            duration = len(ecg_signal) / self.sampling_rate
        time = np.linspace(0, duration, len(ecg_signal))
        
        # Create figure
        fig = go.Figure()
        
        # Add ECG signal trace
        fig.add_trace(go.Scatter(
            x=time,
            y=ecg_signal,
            mode='lines',
            name='ECG Signal',
            line=dict(color='blue', width=1),
            hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.3f}mV<extra></extra>'
        ))
        
        # Add R-peaks if provided
        if r_peaks is not None:
            r_peak_times = r_peaks / self.sampling_rate
            r_peak_values = ecg_signal[r_peaks]
            
            fig.add_trace(go.Scatter(
                x=r_peak_times,
                y=r_peak_values,
                mode='markers',
                name=f'R-peaks ({len(r_peaks)})',
                marker=dict(color='red', size=8, symbol='circle'),
                hovertemplate='R-peak<br>Time: %{x:.3f}s<br>Amplitude: %{y:.3f}mV<extra></extra>'
            ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title='Time (s)',
            yaxis_title='Amplitude (mV)',
            hovermode='x unified',
            showlegend=True,
            height=500
        )
        
        return fig
    
    def plot_spectral_image(self, spectral_image: np.ndarray,
                          title: str = "ECG Spectral Image",
                          method: str = "STFT",
                          figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Plot 2D spectral image
        
        Args:
            spectral_image: 2D spectral image
            title: Plot title
            method: Spectral analysis method
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(spectral_image, cmap='viridis', aspect='auto', origin='lower')
        ax.set_title(f"{title} ({method})")
        ax.set_xlabel('Time')
        ax.set_ylabel('Frequency')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Magnitude')
        
        plt.tight_layout()
        return fig
    
    def plot_spectral_image_interactive(self, spectral_image: np.ndarray,
                                      title: str = "ECG Spectral Image",
                                      method: str = "STFT") -> go.Figure:
        """
        Create interactive spectral image plot
        
        Args:
            spectral_image: 2D spectral image
            title: Plot title
            method: Spectral analysis method
            
        Returns:
            Plotly figure
        """
        fig = go.Figure(data=go.Heatmap(
            z=spectral_image,
            colorscale='Viridis',
            hovertemplate='Time: %{x}<br>Frequency: %{y}<br>Magnitude: %{z:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=f"{title} ({method})",
            xaxis_title='Time',
            yaxis_title='Frequency',
            height=500
        )
        
        return fig
    
    def plot_heartbeat_segments(self, heartbeats: List[np.ndarray],
                              title: str = "Heartbeat Segments",
                              max_plots: int = 12,
                              figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
        """
        Plot multiple heartbeat segments
        
        Args:
            heartbeats: List of heartbeat segments
            title: Plot title
            max_plots: Maximum number of heartbeats to plot
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        n_plots = min(len(heartbeats), max_plots)
        n_cols = 4
        n_rows = (n_plots + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(n_plots):
            row = i // n_cols
            col = i % n_cols
            
            time = np.linspace(0, len(heartbeats[i]) / self.sampling_rate, len(heartbeats[i]))
            axes[row, col].plot(time, heartbeats[i], 'b-', linewidth=1)
            axes[row, col].set_title(f'Heartbeat {i+1}')
            axes[row, col].set_xlabel('Time (s)')
            axes[row, col].set_ylabel('Amplitude (mV)')
            axes[row, col].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_plots, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            axes[row, col].set_visible(False)
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig
    
    def plot_frequency_spectrum(self, ecg_signal: np.ndarray,
                              title: str = "Frequency Spectrum",
                              figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
        """
        Plot frequency spectrum of ECG signal
        
        Args:
            ecg_signal: ECG signal data
            title: Plot title
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # FFT
        fft = np.fft.fft(ecg_signal)
        freqs = np.fft.fftfreq(len(ecg_signal), 1/self.sampling_rate)
        
        # Plot magnitude spectrum
        magnitude = np.abs(fft)
        ax1.plot(freqs[:len(freqs)//2], magnitude[:len(magnitude)//2], 'b-', linewidth=1)
        ax1.set_xlabel('Frequency (Hz)')
        ax1.set_ylabel('Magnitude')
        ax1.set_title('Magnitude Spectrum')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 50)  # Focus on relevant frequency range
        
        # Plot power spectral density
        f, psd = signal.welch(ecg_signal, fs=self.sampling_rate, nperseg=1024)
        ax2.semilogy(f, psd, 'r-', linewidth=1)
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Power Spectral Density')
        ax2.set_title('Power Spectral Density')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 50)
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig
    
    def plot_heart_rate_variability(self, rr_intervals: np.ndarray,
                                  title: str = "Heart Rate Variability",
                                  figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
        """
        Plot heart rate variability analysis
        
        Args:
            rr_intervals: RR intervals in milliseconds
            title: Plot title
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # RR interval time series
        time = np.cumsum(rr_intervals) / 1000  # Convert to seconds
        axes[0, 0].plot(time, rr_intervals, 'b-', linewidth=1)
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('RR Interval (ms)')
        axes[0, 0].set_title('RR Interval Time Series')
        axes[0, 0].grid(True, alpha=0.3)
        
        # RR interval histogram
        axes[0, 1].hist(rr_intervals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 1].set_xlabel('RR Interval (ms)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('RR Interval Distribution')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Poincaré plot
        axes[1, 0].scatter(rr_intervals[:-1], rr_intervals[1:], alpha=0.6, s=20)
        axes[1, 0].set_xlabel('RR(n) (ms)')
        axes[1, 0].set_ylabel('RR(n+1) (ms)')
        axes[1, 0].set_title('Poincaré Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # RR interval differences
        rr_diffs = np.diff(rr_intervals)
        axes[1, 1].plot(rr_diffs, 'g-', linewidth=1)
        axes[1, 1].set_xlabel('Beat Number')
        axes[1, 1].set_ylabel('RR Difference (ms)')
        axes[1, 1].set_title('RR Interval Differences')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig
    
    def plot_model_predictions(self, y_true: np.ndarray, y_pred: np.ndarray,
                             y_pred_proba: np.ndarray,
                             class_names: List[str],
                             title: str = "Model Predictions",
                             max_samples: int = 20) -> go.Figure:
        """
        Plot model predictions with confidence scores
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities
            class_names: List of class names
            title: Plot title
            max_samples: Maximum number of samples to display
            
        Returns:
            Plotly figure
        """
        n_samples = min(len(y_true), max_samples)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('True vs Predicted Labels', 'Prediction Confidence'),
            vertical_spacing=0.1
        )
        
        # Sample indices
        sample_indices = np.random.choice(len(y_true), n_samples, replace=False)
        
        # True vs Predicted
        fig.add_trace(
            go.Scatter(
                x=list(range(n_samples)),
                y=[class_names[y_true[i]] for i in sample_indices],
                mode='markers',
                name='True',
                marker=dict(color='blue', size=10, symbol='circle'),
                text=[f'Sample {i}' for i in sample_indices],
                hovertemplate='Sample: %{text}<br>True: %{y}<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=list(range(n_samples)),
                y=[class_names[y_pred[i]] for i in sample_indices],
                mode='markers',
                name='Predicted',
                marker=dict(color='red', size=10, symbol='x'),
                text=[f'Sample {i}' for i in sample_indices],
                hovertemplate='Sample: %{text}<br>Predicted: %{y}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Prediction confidence
        max_proba = np.max(y_pred_proba[sample_indices], axis=1)
        fig.add_trace(
            go.Bar(
                x=list(range(n_samples)),
                y=max_proba,
                name='Confidence',
                marker=dict(color='green', opacity=0.7),
                text=[f'{p:.3f}' for p in max_proba],
                textposition='auto',
                hovertemplate='Sample: %{x}<br>Confidence: %{y:.3f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            title=title,
            height=600,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Sample Index", row=2, col=1)
        fig.update_yaxes(title_text="Class", row=1, col=1)
        fig.update_yaxes(title_text="Confidence", row=2, col=1)
        
        return fig
    
    def plot_feature_importance(self, feature_names: List[str], 
                              importance_scores: np.ndarray,
                              title: str = "Feature Importance",
                              top_n: int = 20) -> go.Figure:
        """
        Plot feature importance scores
        
        Args:
            feature_names: List of feature names
            importance_scores: Feature importance scores
            title: Plot title
            top_n: Number of top features to display
            
        Returns:
            Plotly figure
        """
        # Sort features by importance
        sorted_indices = np.argsort(importance_scores)[::-1][:top_n]
        top_features = [feature_names[i] for i in sorted_indices]
        top_scores = importance_scores[sorted_indices]
        
        fig = go.Figure(data=[
            go.Bar(
                x=top_scores,
                y=top_features,
                orientation='h',
                marker=dict(color=top_scores, colorscale='Viridis'),
                text=[f'{score:.3f}' for score in top_scores],
                textposition='auto',
                hovertemplate='Feature: %{y}<br>Importance: %{x:.3f}<extra></extra>'
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=max(400, len(top_features) * 25),
            yaxis=dict(autorange="reversed")
        )
        
        return fig
    
    def create_dashboard_data(self, ecg_data: Dict[str, Any]) -> pd.DataFrame:
        """
        Create dashboard data for Streamlit visualization
        
        Args:
            ecg_data: Dictionary containing ECG analysis results
            
        Returns:
            Pandas DataFrame for dashboard
        """
        dashboard_data = []
        
        for sample_id, data in ecg_data.items():
            row = {
                'Sample_ID': sample_id,
                'Arrhythmia_Type': data.get('arrhythmia_type', 'Unknown'),
                'Confidence': data.get('confidence', 0.0),
                'Heart_Rate': data.get('heart_rate', 0),
                'RR_Mean': data.get('rr_mean', 0),
                'RR_Std': data.get('rr_std', 0),
                'RMSSD': data.get('rmssd', 0),
                'Spectral_Centroid': data.get('spectral_centroid', 0),
                'Spectral_Bandwidth': data.get('spectral_bandwidth', 0)
            }
            dashboard_data.append(row)
        
        return pd.DataFrame(dashboard_data)
    
    def plot_dashboard_metrics(self, df: pd.DataFrame) -> go.Figure:
        """
        Create dashboard metrics visualization
        
        Args:
            df: Dashboard DataFrame
            
        Returns:
            Plotly figure
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Arrhythmia Distribution', 'Confidence Distribution',
                          'Heart Rate vs RR Mean', 'Spectral Features'),
            specs=[[{"type": "pie"}, {"type": "histogram"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Arrhythmia distribution
        arrhythmia_counts = df['Arrhythmia_Type'].value_counts()
        fig.add_trace(
            go.Pie(
                labels=arrhythmia_counts.index,
                values=arrhythmia_counts.values,
                name="Arrhythmia Types"
            ),
            row=1, col=1
        )
        
        # Confidence distribution
        fig.add_trace(
            go.Histogram(
                x=df['Confidence'],
                nbinsx=20,
                name="Confidence",
                marker_color='skyblue'
            ),
            row=1, col=2
        )
        
        # Heart Rate vs RR Mean
        fig.add_trace(
            go.Scatter(
                x=df['RR_Mean'],
                y=df['Heart_Rate'],
                mode='markers',
                marker=dict(
                    color=df['Confidence'],
                    colorscale='Viridis',
                    size=8,
                    showscale=True,
                    colorbar=dict(title="Confidence")
                ),
                text=df['Arrhythmia_Type'],
                hovertemplate='RR Mean: %{x}<br>Heart Rate: %{y}<br>Type: %{text}<extra></extra>',
                name="HR vs RR"
            ),
            row=2, col=1
        )
        
        # Spectral features
        fig.add_trace(
            go.Scatter(
                x=df['Spectral_Centroid'],
                y=df['Spectral_Bandwidth'],
                mode='markers',
                marker=dict(
                    color=df['Confidence'],
                    colorscale='Plasma',
                    size=8
                ),
                text=df['Arrhythmia_Type'],
                hovertemplate='Spectral Centroid: %{x}<br>Spectral Bandwidth: %{y}<br>Type: %{text}<extra></extra>',
                name="Spectral Features"
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title="ECG Analysis Dashboard",
            height=800,
            showlegend=False
        )
        
        return fig


# Streamlit-specific visualization functions
def st_plot_ecg_signal(ecg_signal: np.ndarray, title: str = "ECG Signal", 
                      r_peaks: np.ndarray = None, sampling_rate: int = 360):
    """Streamlit wrapper for ECG signal plotting"""
    visualizer = ECGVisualizer(sampling_rate)
    fig = visualizer.plot_ecg_interactive(ecg_signal, title, r_peaks)
    st.plotly_chart(fig, use_container_width=True)


def st_plot_spectral_image(spectral_image: np.ndarray, title: str = "Spectral Image",
                          method: str = "STFT"):
    """Streamlit wrapper for spectral image plotting"""
    visualizer = ECGVisualizer()
    fig = visualizer.plot_spectral_image_interactive(spectral_image, title, method)
    st.plotly_chart(fig, use_container_width=True)


def st_plot_model_results(y_true: np.ndarray, y_pred: np.ndarray, 
                         y_pred_proba: np.ndarray, class_names: List[str],
                         title: str = "Model Results"):
    """Streamlit wrapper for model results plotting"""
    visualizer = ECGVisualizer()
    fig = visualizer.plot_model_predictions(y_true, y_pred, y_pred_proba, 
                                          class_names, title)
    st.plotly_chart(fig, use_container_width=True)


def st_plot_dashboard(df: pd.DataFrame):
    """Streamlit wrapper for dashboard plotting"""
    visualizer = ECGVisualizer()
    fig = visualizer.plot_dashboard_metrics(df)
    st.plotly_chart(fig, use_container_width=True)

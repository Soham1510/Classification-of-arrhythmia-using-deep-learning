"""
Quick Demo Script for ECG Arrhythmia Classification System
Runs a quick demonstration of the system capabilities
"""

import streamlit as st
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    """Run the Streamlit demo"""
    print("Starting ECG Arrhythmia Classification System Demo...")
    print("=" * 60)
    print("This will launch the Streamlit web interface with 12 interactive interfaces.")
    print("Make sure you have installed all dependencies: pip install -r requirements.txt")
    print("=" * 60)
    
    # Launch Streamlit app
    os.system("streamlit run app.py --server.port 8501 --server.address localhost")

if __name__ == "__main__":
    main()

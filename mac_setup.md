# Medical Image Classifier - macOS Setup Guide

Follow these steps to replicate the project on your Mac (Intel or Apple Silicon/M1/M2/M3).

## 1. Prerequisites
- **Terminal**: Open your Terminal app.
- **Anaconda or Miniconda**: If you don't have it, install [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
    - *Tip for M1/M2/M3 Users*: Use **Miniforge** or the Apple Silicon version of Miniconda for native performance.

## 2. Create a Virtual Environment
Run these commands in your terminal to create a clean environment:

```bash
# Create environment named 'med_app' with Python 3.10 or 3.11
conda create -n med_app python=3.11 -y

# Activate the environment
conda activate med_app
```

## 3. Project Files
Ensure you have the following files in a folder (e.g., `medical_image_app/`):
- `app.py`
- `model_utils.py`
- `requirements.txt`

## 4. Install Dependencies
Install the required libraries.

```bash
# Install dependencies
pip install -r requirements.txt
```

> **Note for Apple Silicon (M1/M2/M3)**:
> If you want hardware acceleration, PyTorch uses `MPS` (Metal Performance Shaders) instead of `CUDA`.
> However, for this specific app, **CPU mode** is fast enough and most compatible. The current code defaults to CPU if CUDA is missing, so it will work out of the box.

## 5. Run the App
Navigate to your project folder and launch Streamlit:

```bash
cd /path/to/medical_image_app
python -m streamlit run app.py
```

## Troubleshooting Common Mac Issues

### "Command not found: streamlit"
Use `python -m streamlit run app.py` instead of just `streamlit run app.py`.

### "libomp.dylib" errors (Intel Macs)
If you see an error about `libomp`, install it via Homebrew:
```bash
brew install libomp
```

### Matplotlib backend issues
If you get a "Python is not installed as a framework" error (rare with Conda), create a file `~/.matplotlib/matplotlibrc` and add:
```
backend: TkAgg
```
Or simply rely on Streamlit's inline plotting which usually bypasses this.

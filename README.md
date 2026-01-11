# Medical Image Classifier with Explainability

A Streamlit-based web application for classifying medical X-ray images using TorchXRayVision models. This app includes explainability features like Grad-CAM to visualize model predictions.

## Features

- **Multi-Model Support**: Choose from various pretrained models (DenseNet, ResNet, etc.) from TorchXRayVision.
- **Pneumonia Detection**: Specialized check for Pneumonia with a custom threshold.
- **Explainability**:
    - **Grad-CAM**: Visualize which parts of the image influenced the prediction.
    - **Intermediate Activations**: View the output of the last convolutional layer.
- **User-Friendly Interface**: Simple drag-and-drop interface for X-ray images.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Create a virtual environment** (Recommended):
    ```bash
    conda create -n med_app python=3.11 -y
    conda activate med_app
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the Streamlit app:

```bash
python -m streamlit run app.py
```

Open your browser to the URL shown (usually `http://localhost:8501`).

## Mac Setup

See [mac_setup.md](mac_setup.md) for detailed instructions on setting up this project on macOS.

## Credits

- **TorchXRayVision**: [https://github.com/mlmed/torchxrayvision](https://github.com/mlmed/torchxrayvision)
- **Streamlit**: [https://streamlit.io/](https://streamlit.io/)
# medicall-image-app

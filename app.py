import streamlit as st
from PIL import Image
import model_utils
import torch
import numpy as np

st.set_page_config(page_title="Medical Image Classifier (TorchXRayVision)", layout="wide")

st.title("Medical Image Classification App (TorchXRayVision)")
st.write("Upload a chest X-ray image to classify pathologies using TorchXRayVision models.")

# Sidebar for model selection
st.sidebar.header("Model Configuration")
model_options = [
    "densenet121-res224-all",
    "densenet121-res224-rsna",
    "densenet121-res224-nih",
    "densenet121-res224-pc",
    "densenet121-res224-chex",
    "densenet121-res224-mimic_nb",
    "densenet121-res224-mimic_ch",
]
selected_model_name = st.sidebar.selectbox("Select Model", model_options)

# Explainability controls
st.sidebar.subheader("Explainability / Debug")
enable_gradcam = st.sidebar.checkbox("Show Grad-CAM", value=True)
use_top_label = st.sidebar.checkbox("Use top predicted label for Grad-CAM", value=True)
manual_label = st.sidebar.selectbox("Manual Grad-CAM label", model_utils.get_default_labels(), index=0)

show_intermediate = st.sidebar.checkbox("Show intermediate activations", value=False)

# Load model
@st.cache_resource
def get_model(name):
    return model_utils.load_model(name)

try:
    with st.spinner(f"Loading {selected_model_name}..."):
        model, _ = get_model(selected_model_name)
    st.sidebar.success(f"{selected_model_name} loaded successfully!")
except Exception as e:
    st.sidebar.error(f"Error loading model: {e}")

# Main area
col1, col2 = st.columns(2)

with col1:
    st.header("Input Image")
    uploaded_file = st.file_uploader("Choose a Chest X-ray...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Convert to grayscale for X-ray analysis
        image = Image.open(uploaded_file).convert('L')
        st.image(image, caption='Uploaded X-ray', use_column_width=True)
        
        # Preprocess
        try:
            input_batch = model_utils.preprocess_image(image)
        except Exception as e:
            st.error(f"Error preprocessing image: {e}")
            input_batch = None

with col2:
    st.header("Results")
    if uploaded_file is not None and model is not None and input_batch is not None:
        if st.button("Classify Pathologies"):
            with st.spinner("Analyzing..."):
                try:
                    # 1. Standard Predictions
                    predictions = model_utils.predict(model, input_batch)
                    
                    # --- Custom Pneumonia Check ---
                    # Find Pneumonia score specifically
                    pneumonia_score = None
                    for label, score in predictions:
                        if "Pneumonia" in label:
                            pneumonia_score = score
                            break
                    
                    # If not in top-k, we might need to look deeper, but usually it's there if relevant.
                    # Better: get all probs and find index.
                    logits = model_utils.run_logits(model, input_batch)
                    probs = torch.sigmoid(logits)
                    
                    if hasattr(model, "pathologies"):
                        labels = model.pathologies
                    else:
                        labels = model_utils.get_default_labels()
                        
                    if "Pneumonia" in labels:
                        p_idx = labels.index("Pneumonia")
                        p_score = probs[p_idx].item()
                        
                        st.subheader("Pneumonia Status")
                        if p_score > 0.60:
                            st.error(f"⚠️ **PNEUMONIA DETECTED** ({p_score*100:.2f}%)")
                        else:
                            st.success(f"✅ **NO PNEUMONIA DETECTED** ({p_score*100:.2f}%)")
                        st.divider()
                    # ------------------------------

                    st.subheader("All Detected Pathologies (Top 10):")
                    for label, score in predictions:
                        st.progress(score)
                        st.write(f"**{label}**: {score*100:.2f}%")
                    
                    # 2. Grad-CAM
                    # logits already computed above
                    probs = torch.sigmoid(logits)
                    labels = model_utils.get_default_labels()

                    # Decide target index
                    if use_top_label:
                        target_idx = int(torch.argmax(probs).item())
                        target_label = labels[target_idx]
                    else:
                        target_label = manual_label
                        target_idx = labels.index(target_label)

                    if enable_gradcam:
                        try:
                            cam = model_utils.GradCAM(model)(input_batch, target_idx)
                            overlay = model_utils.make_overlay(image, cam, alpha=0.35)
                            st.subheader(f"Grad-CAM: {target_label}")
                            st.image(overlay, use_column_width=True)
                        except Exception as e:
                            st.warning(f"Grad-CAM failed: {e}")

                    # 3. Intermediate Activations
                    if show_intermediate:
                        try:
                            # Example: hook last conv only (same as Grad-CAM target layer)
                            last_conv = model_utils._find_last_conv2d(model)
                            handles, acts = model_utils.register_activation_hooks(model, [last_conv])

                            # forward once to populate activations
                            _ = model_utils.run_logits(model, input_batch)

                            model_utils.remove_hooks(handles)

                            st.subheader("Intermediate activations")
                            for k, t in acts.items():
                                st.write(f"{k}: shape={tuple(t.shape)}, min={float(t.min()):.3f}, max={float(t.max()):.3f}, mean={float(t.mean()):.3f}")

                                # If it's [1,C,H,W] or [C,H,W], show first 8 channels
                                if t.ndim == 4:
                                    feat = t[0]  # [C,H,W]
                                elif t.ndim == 3:
                                    feat = t
                                else:
                                    continue

                                c = min(8, feat.shape[0])
                                imgs = []
                                for i in range(c):
                                    ch = feat[i].numpy()
                                    ch = ch - ch.min()
                                    ch = ch / (ch.max() + 1e-8)
                                    imgs.append((ch * 255).astype(np.uint8))

                                st.image(imgs, caption=[f"ch{i}" for i in range(c)], width=120)
                        except Exception as e:
                            st.warning(f"Intermediate hook display failed: {e}")

                except Exception as e:
                    st.error(f"Error during inference: {e}")
    elif uploaded_file is None:
        st.info("Please upload an X-ray image to start.")

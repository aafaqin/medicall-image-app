import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import torchxrayvision as xrv
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.cm as cm

# Recommended model for POC: broad labels trained ("all")
DEFAULT_XRV_MODEL = "densenet121-res224-all"

def load_model(model_name: str = DEFAULT_XRV_MODEL):
    """
    Loads a TorchXRayVision model from HF hub.
    """
    # Official pattern: xrv.models.get_model(name)
    try:
        model = xrv.models.get_model(model_name)
        model.eval()
        return model, model_name
    except Exception as e:
        raise RuntimeError(f"Failed to load model {model_name}: {e}")

def _pil_to_xray_array(image: Image.Image) -> np.ndarray:
    """
    Convert PIL image -> numpy 2D array expected by TorchXRayVision pipeline.
    """
    img = np.array(image)

    # If RGB, convert to single channel (use first channel; CXR is effectively grayscale)
    if img.ndim == 3:
        img = img[:, :, 0]

    # Normalize like TorchXRayVision examples:
    # "convert 8-bit image to [-1024, 1024] range"
    img = xrv.datasets.normalize(img, 255)

    # Add channel dimension: [1, H, W]
    img = img[None, :, :]
    return img

def preprocess_image(image: Image.Image, img_size: int = 224) -> torch.Tensor:
    """
    TorchXRayVision-style preprocessing:
    center-crop + resize to model input (224 for res224 models).
    """
    img = _pil_to_xray_array(image)

    transform = T.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(img_size),
    ])

    img = transform(img)  # still numpy
    x = torch.from_numpy(img).unsqueeze(0).float()  # [1, 1, H, W]
    return x

def predict(model, input_batch: torch.Tensor, topk: int = 10):
    """
    Multi-label outputs -> sigmoid probabilities.
    Returns top-k (pathology, prob).
    """
    if torch.cuda.is_available():
        model = model.to("cuda")
        input_batch = input_batch.to("cuda")

    with torch.no_grad():
        logits = model(input_batch).cpu()[0]  # [num_labels]

    probs = torch.sigmoid(logits)

    # Use model-specific pathologies if available, otherwise default
    if hasattr(model, "pathologies") and model.pathologies:
        labels = model.pathologies
    else:
        labels = xrv.datasets.default_pathologies

    # Ensure we don't request more topk than available labels
    k = min(topk, probs.numel())
    top_probs, top_idx = torch.topk(probs, k=k)
    
    results = [(labels[i], float(top_probs[j])) for j, i in enumerate(top_idx)]
    return results

# --- Grad-CAM + intermediate hooks utilities ---

def get_default_labels():
    # Works for torchxrayvision models (18 standard pathologies)
    return xrv.datasets.default_pathologies

def _find_last_conv2d(model: nn.Module) -> nn.Module:
    """
    Robustly find the last Conv2d layer in any model.
    This avoids relying on model-specific layer names.
    """
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No nn.Conv2d layer found in the model for Grad-CAM.")
    return last

class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.model.eval()

        self.target_layer = target_layer if target_layer is not None else _find_last_conv2d(model)

        self.activations = None
        self.gradients = None

        # Forward hook: save activations
        def fwd_hook(module, inp, out):
            self.activations = out

        # Backward hook: save gradients wrt activations
        def bwd_hook(module, grad_in, grad_out):
            # grad_out is a tuple; first element is gradient wrt output
            self.gradients = grad_out[0]

        self._h1 = self.target_layer.register_forward_hook(fwd_hook)
        # full_backward_hook is safer than backward_hook
        self._h2 = self.target_layer.register_full_backward_hook(bwd_hook)

    def remove(self):
        self._h1.remove()
        self._h2.remove()

    def __call__(self, input_batch: torch.Tensor, target_index: int) -> torch.Tensor:
        """
        Returns CAM as a float tensor [H, W] in [0,1] on CPU.
        """
        device = next(self.model.parameters()).device
        x = input_batch.to(device)

        # Need gradients for Grad-CAM
        self.model.zero_grad(set_to_none=True)

        logits = self.model(x)              # [1, num_labels]
        score = logits[0, target_index]     # scalar
        score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # activations, gradients: [1, C, H, W]
        acts = self.activations
        grads = self.gradients

        # Channel-wise weights: global average pool gradients over spatial dims
        weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        cam = (weights * acts).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)

        # Normalize to [0,1]
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu()

def make_overlay(pil_gray: Image.Image, cam_01: torch.Tensor, alpha: float = 0.35) -> Image.Image:
    """
    pil_gray: 'L' image
    cam_01: torch tensor [H,W] in [0,1] (usually smaller than input)
    Returns RGB PIL overlay.
    """
    # Convert input to numpy
    base = np.array(pil_gray).astype(np.float32)
    h, w = base.shape

    # Resize CAM to input size
    cam_t = cam_01[None, None, :, :]  # [1,1,hc,wc]
    cam_rs = F.interpolate(cam_t, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()

    # Colorize CAM
    heat = cm.jet(cam_rs)[:, :, :3]  # RGB in [0,1]
    heat = (heat * 255.0).astype(np.float32)

    # Convert base to 3-channel
    base3 = np.stack([base, base, base], axis=-1)

    overlay = (1 - alpha) * base3 + alpha * heat
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    return Image.fromarray(overlay, mode="RGB")

def run_logits(model, input_batch: torch.Tensor) -> torch.Tensor:
    """
    Forward pass returning raw logits on CPU [num_labels].
    Useful when you want both probs + Grad-CAM target selection.
    """
    if torch.cuda.is_available():
        model = model.to("cuda")
        input_batch = input_batch.to("cuda")

    with torch.no_grad():
        logits = model(input_batch).cpu()[0]
    return logits

# ---- Intermediate activations capture ----

def register_activation_hooks(model: nn.Module, layers: list[nn.Module]):
    """
    Register forward hooks on given modules. Returns (handles, activations_dict).
    activations_dict values are torch tensors (detached, on CPU).
    """
    acts = {}

    handles = []
    for i, layer in enumerate(layers):
        key = f"layer_{i}_{layer.__class__.__name__}"

        def _hook(k):
            def hook_fn(module, inp, out):
                # store first item (batch=1)
                t = out.detach().cpu()
                acts[k] = t
            return hook_fn

        handles.append(layer.register_forward_hook(_hook(key)))

    return handles, acts

def remove_hooks(handles):
    for h in handles:
        h.remove()

import torch
from PIL import Image
import model_utils
import numpy as np

def test_inference():
    print("Testing model loading...")
    try:
        model, name = model_utils.load_model("densenet121-res224-all")
        print(f"Model {name} loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    print("Testing preprocessing...")
    # Create a dummy image (random noise) - simulating grayscale
    dummy_image = Image.fromarray(np.random.randint(0, 255, (300, 300), dtype=np.uint8))
    
    try:
        input_batch = model_utils.preprocess_image(dummy_image)
        print(f"Preprocessing successful. Input shape: {input_batch.shape}")
    except Exception as e:
        print(f"Failed to preprocess image: {e}")
        return

    print("Testing inference...")
    try:
        predictions = model_utils.predict(model, input_batch)
        print("Inference successful. Top predictions:")
        for label, score in predictions:
            print(f"{label}: {score:.4f}")
    except Exception as e:
        print(f"Failed to run inference: {e}")
        return

if __name__ == "__main__":
    test_inference()

import torchxrayvision as xrv

models_to_check = [
    "densenet121-res224-rsna",
    "densenet121-res224-nih",
    "densenet121-res224-chex"
]

for name in models_to_check:
    try:
        model = xrv.models.get_model(name)
        print(f"\nModel: {name}")
        print(f"Pathologies: {model.pathologies}")
    except Exception as e:
        print(f"Error loading {name}: {e}")

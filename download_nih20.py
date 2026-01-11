import os
import random
from collections import defaultdict

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

# Output
OUT_DIR = "nih_sanity_20"
os.makedirs(OUT_DIR, exist_ok=True)

# NIH label mapping (from the dataset card)
ID2NAME = {
    0: "No Finding",
    1: "Atelectasis",
    2: "Cardiomegaly",
    3: "Effusion",
    4: "Infiltration",
    5: "Mass",
    6: "Nodule",
    7: "Pneumonia",
    8: "Pneumothorax",
    9: "Consolidation",
    10: "Edema",
    11: "Emphysema",
    12: "Fibrosis",
    13: "Pleural_Thickening",
    14: "Hernia",
}

def label_names(lbl):
    # HF dataset returns labels as list of ints for multi-label samples (as shown in dataset card examples)
    if isinstance(lbl, (list, tuple)):
        return [ID2NAME[int(x)] for x in lbl]
    return [ID2NAME[int(lbl)]]

def safe_name(s: str) -> str:
    return s.replace(" ", "_").replace("/", "_").replace("__", "_")

def main(n_total=20, per_class_cap=3, seed=42):
    random.seed(seed)

    # Try streaming first (fast, minimal download); fallback to normal if needed.
    try:
        ds = load_dataset("alkzar90/NIH-Chest-X-ray-dataset", split="train", streaming=True)
        iterator = iter(ds)
        streaming = True
    except Exception:
        ds = load_dataset("alkzar90/NIH-Chest-X-ray-dataset", split="train")
        iterator = iter(ds)
        streaming = False

    picked = []
    counts = defaultdict(int)

    # Strategy: collect diverse labels (cap per label) until we hit n_total
    pbar = tqdm(total=n_total, desc="Collecting NIH samples")
    while len(picked) < n_total:
        try:
            ex = next(iterator)
        except StopIteration:
            break

        lbls = label_names(ex["labels"])
        # pick a "primary" label for balancing; prefer non-"No Finding" if present
        primary = next((x for x in lbls if x != "No Finding"), lbls[0])

        if counts[primary] >= per_class_cap:
            continue

        img = ex["image"]  # PIL Image per dataset card
        # build filename
        tag = "-".join([safe_name(x) for x in lbls[:3]])
        fn = f"nih_{len(picked):02d}_{tag}.png"
        out_path = os.path.join(OUT_DIR, fn)
        img.save(out_path)

        picked.append({
            "filename": fn,
            "labels": "|".join(lbls),
            "primary_label": primary,
            "source": "alkzar90/NIH-Chest-X-ray-dataset",
            "streaming": streaming,
        })
        counts[primary] += 1
        pbar.update(1)

    pbar.close()

    df = pd.DataFrame(picked)
    df.to_csv(os.path.join(OUT_DIR, "samples.csv"), index=False)

    print(f"\nSaved {len(df)} images to: {OUT_DIR}/")
    print(f"CSV written to: {OUT_DIR}/samples.csv")
    print("\nClass counts:")
    print(df["primary_label"].value_counts())

if __name__ == "__main__":
    main()

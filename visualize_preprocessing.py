
import cv2
import matplotlib.pyplot as plt
import json
import random

from project_config import IMAGE_DIR, TUNING_IDS_FILE
from preprocessing import preprocess


# Select 10 reproducible images from tuning split
with open(TUNING_IDS_FILE) as f:
    tuning_ids = json.load(f)

rng = random.Random(42)
sample_ids = rng.sample(tuning_ids, min(10, len(tuning_ids)))


PIPELINES = [
    "Raw",
    "Gamma",
    "CLAHE",
    "NLM",
    "Gamma_CLAHE",
    "Gamma_CLAHE_NLM",
    "NLM_Gamma_CLAHE",
]


for image_id in sample_ids:

    image_path = IMAGE_DIR / f"{image_id}.png"
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for index, name in enumerate(PIPELINES):

        output = preprocess(image, name)
        output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

        axes[index].imshow(output)
        axes[index].set_title(name)
        axes[index].axis("off")

    for index in range(len(PIPELINES), len(axes)):
        axes[index].axis("off")

    plt.suptitle(f"DARK FACE Image {image_id}")
    plt.tight_layout()

    output_dir = "results/preprocessing_visualizations"
    import os
    os.makedirs(output_dir, exist_ok=True)

    plt.savefig(
        f"{output_dir}/{image_id}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved visualization for image {image_id}")

print("\nAll visualizations generated.")

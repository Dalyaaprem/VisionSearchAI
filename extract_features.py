
import numpy as np
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array

# 1. Dataset location
dataset_path = Path("dataset/images/caltech-101/101_ObjectCategories")

if not dataset_path.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {dataset_path}"
    )

# 2. Find all images
image_extensions = {".jpg", ".jpeg", ".png"}

image_paths = sorted([
    path for path in dataset_path.rglob("*")
    if path.is_file() and path.suffix.lower() in image_extensions
])

print("Total images found:", len(image_paths))

if not image_paths:
    raise ValueError("No images found in the dataset!")

# 3. Load pretrained MobileNetV2
print("\nLoading MobileNetV2...")

model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

print("MobileNetV2 loaded successfully!")

# 4. Extract features in batches
features_list = []
valid_paths = []

batch_size = 32
batch_images = []
batch_paths = []

print("\nStarting feature extraction...")

for index, image_path in enumerate(image_paths, start=1):

    try:
        image = load_img(
            image_path,
            target_size=(224, 224)
        )

        image_array = img_to_array(image)
        image_array = preprocess_input(image_array)

        batch_images.append(image_array)
        batch_paths.append(str(image_path))

    except Exception as error:
        print(f"Skipping image: {image_path}")
        print("Reason:", error)
        continue

    # Process each full batch
    if len(batch_images) == batch_size:

        batch = np.array(batch_images, dtype=np.float32)

        batch_features = model.predict(
            batch,
            verbose=0
        )

        features_list.extend(batch_features)
        valid_paths.extend(batch_paths)

        batch_images = []
        batch_paths = []

    if index % 320 == 0:
        print(f"Processed {index}/{len(image_paths)} images")

# 5. Process remaining images
if batch_images:

    batch = np.array(batch_images, dtype=np.float32)

    batch_features = model.predict(
        batch,
        verbose=0
    )

    features_list.extend(batch_features)
    valid_paths.extend(batch_paths)

# 6. Save extracted features
features = np.array(features_list, dtype=np.float32)
valid_paths = np.array(valid_paths)

np.savez_compressed(
    "image_features.npz",
    features=features,
    image_paths=valid_paths
)

# 7. Display results
print("\n" + "=" * 45)
print("FEATURE EXTRACTION COMPLETED!")
print("=" * 45)

print("Total valid images:", len(valid_paths))
print("Feature matrix shape:", features.shape)
print("Features saved to: image_features.npz")
